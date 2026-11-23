"""Freeze a small candidate menu from development data before running validation."""

import argparse, json
import pandas as pd
from grid import evaluate, ALT, OTHER
from model import KEYS, front, old, path, read, save, select


def run(tables, key):
    out = path(key)
    legacy = old.ROOT / "results" / key
    scores = pd.read_csv(legacy / "options.csv")
    subset = scores[scores.spec.str.startswith(("drop_", "pool_"))]
    geom = subset[subset.loss99 <= 0.01].sort_values(["dim", "loss99", "spec"])
    high = (
        subset.sort_values(["ari", "loss99", "spec"], ascending=[False, True, True])
        .iloc[0]
        .spec
    )
    families = {
        "baseline": "full",
        "direct": json.loads((legacy / "locked.json").read_text())["targets"][1],
        "aggregate": json.loads((legacy / "locked.json").read_text())["targets"][2],
        "weights": "weighted",
        "stability_only": high,
        "geometry_only": geom.iloc[0].spec if len(geom) else "full",
    }
    _, c, _, _ = read(tables, key)
    tr, _ = old.split(len(c))
    g = pd.read_csv(out / "grid.csv")
    for spec in sorted(set(families.values()) - set(g.spec)):
        add = evaluate(c[tr], spec, ALT if key == "01" else OTHER, 61000, 4)
        add["spec"] = spec
        add["pareto"] = front(
            add,
            dict(
                own=1,
                q95=1,
                largest=1,
                sil=-1,
                hyper=-1,
                multi=-1,
                peerweak_multi=1,
                k=1,
            ),
        )
        g = pd.concat([g, add], ignore_index=True)
    lock = {}
    sens = []
    for spec, a in g.groupby("spec"):
        for cap in [0.3, 0.4, 0.5, 1.0]:
            for radius in [0.55, 0.7, 0.85]:
                winner, comp = select(a, cap, radius)
                sens.append(
                    dict(
                        spec=spec,
                        cap=cap,
                        radius=radius,
                        algorithm=winner.algorithm,
                        k=int(winner.k),
                        compromise=comp,
                    )
                )
                if cap == 0.4 and radius == 0.7:
                    lock[spec] = dict(
                        algorithm=winner.algorithm, k=int(winner.k), compromise=comp
                    )
    save(out / "expanded_grid.csv", g)
    save(out / "thresholds.csv", sens)
    (out / "stageA.json").write_text(
        json.dumps(dict(families=families, models=lock), indent=2)
    )
    print(key, lock, flush=True)


if __name__ == "__main__":
    import sys

    for k in KEYS:
        run(sys.argv[1], k)
