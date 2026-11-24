"""Common-realization controls and a targeted retrospective comparison in Rostov."""

from pilot import tables
from search import (
    MODELS,
    ROOT,
    atom,
    coords,
    dist,
    fit,
    merged,
    name,
    np,
    overlap,
    pd,
    project,
    seed,
    stage_a,
    v,
)
from selection9 import geometry, quick
from scipy.stats import t
from itertools import combinations
import sys


def run_case(key):
    folder = ROOT / "results" / key
    f, c, p, names = v.read_data(tables, key)
    d = p.shape[1]
    full = atom(d)
    old = (
        pd.read_csv(ROOT.parent / "v7" / "SUMMARY.csv", dtype={"id": str})
        .set_index("id")
        .loc[key]
    )
    alt = pd.read_csv(
        ROOT.parent / "v8" / "results" / f"features_{key}.csv"
    ).chosen.iloc[0]
    s = full
    if alt != "full":
        j, l = v.old.removed(alt)
        s = merged(full, full[j], full[l])
    n = (
        pd.read_csv(folder / "decisions.csv", dtype={"s": str})
        .query('mode=="adaptive" and direction=="cluster" and strict==False')
        .iloc[0]
    )
    m = pd.read_csv(folder / "metrics.csv", dtype={"s": str})
    b = m[m.s == name(full)].iloc[0]
    entries = {
        "7_full": (full, old.algorithm, int(old.k)),
        "8_RC": (s, old.algorithm, int(old.k)),
        "9_full": (full, b.alg, int(b.k)),
        "9_primary": (tuple(map(int, n.s.split("."))), n.alg, int(n.k)),
    }
    if alt != "full":
        entries["8_pair_at_9_resolution"] = (s, b.alg, int(b.k))
    F = dist(p)
    cache = {}
    rows = []
    gg = []
    for tag, conf in entries.items():
        if conf not in cache:
            subset, alg, k = conf
            D = dist(project(p, subset))
            y, md = fit(D, (alg, k))
            q, g, *_ = v.old.quality(F, y, md)
            stability = {}
            for model in MODELS:
                ar = []
                for r in range(8):
                    x = stage_a.shares(stage_a.draw(c, seed(27000000, model, r), model))
                    zz, _ = fit(dist(project(x, subset)), (alg, k))
                    ar.append(overlap(y, zz)[0])
                stability[model] = np.mean(ar)
            cache[conf] = (q, g, stability)
        q, g, stability = cache[conf]
        rows.append(
            dict(
                key=key,
                method=tag,
                s=name(conf[0]),
                alg=conf[1],
                k=conf[2],
                dim=coords(conf[0], d),
                **q,
                **stability,
            )
        )
        for group in g:
            gg.append(dict(key=key, method=tag, **group))
    pd.DataFrame(rows).to_csv(folder / "previous.csv", index=False)
    pd.DataFrame(gg).to_csv(folder / "groups.csv", index=False)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        run_case(key)
        print(key, flush=True)
