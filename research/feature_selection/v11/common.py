from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
sys.path.insert(0, str(ROOT.parent / "v10"))
from experiments import (
    synth as development,
    data,
    old_run,
    Trial,
    atom,
    coords,
    project,
    dist,
    fit,
    v,
    overlap,
    stage_a,
    rowkey,
    select_grid,
    spec,
    name,
    panel,
    KS,
    ordered,
    geometry,
    historical,
)
from search10 import search


def save(section, key, rows):
    path = OUT / section
    path.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path / (key + ".csv"), index=False)


def dataset_key(sc, i):
    return f"{sc}_{i:02}"


def truth_state(d, blocks):
    unions = tuple(sum(1 << j for j in b) for b in blocks)
    return tuple(
        sorted(unions + tuple(a for a in atom(d) if not any(a & u for u in unions)))
    )


def evaluation(s, y, labels, d, blocks):
    true = {sum(1 << j for j in b) for b in blocks}
    grouped = {b for b in s if b.bit_count() > 1}
    missing = sum(
        1 for b in atom(d) if not any(b & m for m in s) and not any(b & t for t in true)
    )
    return dict(
        dim=coords(s, d),
        exact=s == truth_state(d, blocks) if true else np.nan,
        found=len(grouped & true),
        false_reduction=bool(grouped - true or missing) if y is not None else np.nan,
        latent=overlap(y, labels)[0] if y is not None else np.nan,
    )


def replay(c, y, blocks, key, archived=True, section="replay"):
    start = perf_counter()
    old = old_run(c, export_curve=False)
    time9 = perf_counter() - start
    start = perf_counter()
    tr = Trial(c)
    base, w, _, lines = tr.run()
    time10 = perf_counter() - start
    rows = []
    p = stage_a.shares(c)
    for version, dirn in [
        (ver, dr) for ver in (9, 10) for dr in ("geometry", "cluster")
    ]:
        if version == 9:
            r = (
                old["decisions"]
                .query("mode=='adaptive' and direction==@dirn and strict==False")
                .iloc[0]
            )
            s, alg, k = r.s, r.alg, int(r.k)
        else:
            s, alg, k = rowkey(w["adaptive", dirn])
        z = fit(dist(project(p, s)), (alg, k))[0]
        g = tr.full(dict(s=s, alg=alg, k=k))
        rows.append(
            dict(
                ver=version,
                direction=dirn,
                s=name(s),
                alg=alg,
                k=k,
                q=g["q"],
                c10=g["c10"],
                seconds=time9 if version == 9 else time10,
                **evaluation(s, y, z, c.shape[1], blocks),
            )
        )
    if archived:
        sc, i = map(int, key.split("_"))
        past = pd.read_csv(
            ROOT.parent / "v10/results/synthetic" / f"{sc}_{i}.csv", dtype={"spec": str}
        ).set_index("kind")
        for r in rows:
            a = past.loc[("v9_" if r["ver"] == 9 else "adaptive_") + r["direction"]]
            assert (
                r["s"] == a.spec
                and r["alg"] == a.alg
                and r["k"] == a.k
                and abs(r["q"] - a.q) < 1e-10
            )
        bank = []
        for r in old["finals"].itertuples():
            bank.append(
                dict(
                    ver=9,
                    mode=r.mode,
                    direction=r.direction,
                    s=name(r.s),
                    alg=r.alg,
                    k=r.k,
                )
            )
        for r in lines:
            bank.append(
                dict(
                    ver=10,
                    mode=r["mode"],
                    direction="both",
                    s=r["spec"],
                    alg=r["alg"],
                    k=r["k"],
                )
            )
        bank.append(
            dict(
                ver=9,
                mode="base",
                direction="both",
                s=name(old["base"][0]),
                alg=old["base"][1],
                k=old["base"][2],
            )
        )
        bank.append(
            dict(
                ver=10,
                mode="base",
                direction="both",
                s=name(base["s"]),
                alg=base["alg"],
                k=base["k"],
            )
        )
        save("banks", key, bank)
        pool9 = set(old["search"].loc[old["search"].short, "s"])
        pool10 = tr.short
        save(
            "screens",
            key,
            [
                dict(
                    s=name(s),
                    v9=s in pool9,
                    v10=s in pool10,
                    actually_evaluated_both=True,
                )
                for s in sorted(tr.candidates)
            ],
        )
    save(section, key, rows)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        sc, i = map(int, arg.split("_"))
        replay(*development(sc, i), dataset_key(sc, i))
