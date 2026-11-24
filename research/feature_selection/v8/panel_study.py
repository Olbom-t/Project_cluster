import time, sys
import resource
import pandas as pd
from method import ROOT, selection, panels, assess, v, MODELS, stage_a, seed
from sklearn.metrics import adjusted_rand_score
from pathlib import Path

tables = Path(sys.argv[1])
key = sys.argv[2]
mode = sys.argv[3]
_, c, _, _ = v.read_data(tables, key)
extended = len(sys.argv) > 4
data = []
start = time.perf_counter()
grid = None if extended else [3, 5, 12]
prefix = "extended" if extended else "panels"


def search(x, b):
    return selection(x, mode=mode, base=b, reps=32 if extended else 4, grid=grid)


ident = search(c, 1100000)
search_time = time.perf_counter() - start
y, q, _ = assess(c, "full", ident)
for h, m in enumerate(MODELS):
    for rep in range(3):
        x = stage_a.draw(c, seed(8500000, m, rep), m)
        b = 8600000 + 1000 * h + 100 * rep
        choice = search(x, b)
        z, newq, _ = assess(x, "full", choice)
        fixed, _, _ = assess(x, "full", ident)
        data.append(
            dict(
                key=key,
                mode=mode,
                algorithm=ident[0],
                k=ident[1],
                model=m,
                rep=rep,
                selected=choice[0],
                new_k=choice[1],
                ari=adjusted_rand_score(y, z),
                fixed=adjusted_rand_score(y, fixed),
                q95=q["q95"],
                outer_q95=newq["q95"],
                search_s=search_time,
            )
        )
for row in data:
    row.update(
        total_s=time.perf_counter() - start,
        peak_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    )
out = ROOT / "results"
pd.DataFrame(data).to_csv(out / f"{prefix}_{key}_{mode}.csv", index=False)
if mode == "B" and not extended:
    from method import selection as pick

    rows = []
    for i, ix in enumerate(panels(len(c), "B")):
        for b in [1100000, 1105544]:
            a, k = pick(c[ix], mode="C", base=b, reps=32 if extended else 4, grid=grid)
            rows.append(dict(key=key, panel=i, stream=b, algorithm=a, k=k))
    pd.DataFrame(rows).to_csv(out / f"cross_{key}.csv", index=False)
print(key, mode, flush=True)
