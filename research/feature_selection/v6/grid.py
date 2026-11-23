"""Development grid and deterministic lock of model/feature candidates."""

import argparse, json
import numpy as np
import pandas as pd
from model import (
    read,
    path,
    save,
    shares,
    draw,
    project,
    fits,
    distributions,
    assess,
    peer_average,
    select,
    front,
    old,
    MODELS,
    KEYS,
)

ALT = [5, 8, 12, 16, 20, 24, 28, 32, 36, 40, 45, 50, 60, 70, 80]
OTHER = [5, 8, 12, 20, 32, 50, 80]


def evaluate(
    c, spec, ks, seed, reps, algorithms=("medoids", "hierarchy"), choices=None
):
    p = shares(c)
    F = old.dist(p)
    w = old.reliability_weights(p, c.sum(1))
    D = old.dist(project(p, spec, w)) if spec != "full" else F
    opts = list(fits(D, ks, algorithms))
    if choices is not None:
        opts = [x for x in opts if (x[0], x[1]) in choices]
    base = {(a, k): y for a, k, y, md in opts}
    rows = {(a, k): dict(algorithm=a, k=k, **assess(F, y, md)) for a, k, y, md in opts}
    for model in MODELS:
        series = {key: [] for key in rows}
        peers = {key: [] for key in rows}
        match = {key: [] for key in rows}
        groups = {key: [] for key in rows}
        for r in range(reps):
            v = draw(c, seed + 10000 * (model == "multi") + r, model)
            q = shares(v)
            D = old.dist(project(q, spec, w))
            for a, k, z, _ in fits(D, ks, algorithms):
                key = (a, k)
                if key not in base:
                    continue
                ari, ok, pj, gj = distributions(base[key], z)
                series[key].append(ari)
                peers[key].append(pj)
                match[key].append(ok)
                groups[key].append(gj)
        for key, row in rows.items():
            pj = peer_average(np.array(peers[key]))
            row.update(
                {
                    model: np.mean(series[key]),
                    "ari10_" + model: np.quantile(series[key], 0.1),
                    "peerweak_"
                    + model: (
                        np.mean(pj[np.isfinite(pj)] < 0.5)
                        if np.isfinite(pj).any()
                        else 1.0
                    ),
                    "weak_" + model: np.mean(np.mean(match[key], 0) < 0.8),
                    "groupJ_" + model: np.median(np.mean(groups[key], 0)),
                }
            )
    return pd.DataFrame(rows.values())


def run(tables, key):
    _, c, _, _ = read(tables, key)
    train, hold = old.split(len(c))
    c = c[train]
    out = path(key)
    historic = json.loads((old.ROOT / "results" / key / "locked.json").read_text())
    ks = ALT if key == "01" else OTHER
    specs = ["full", *historic["targets"][1:]]
    cfg = {}
    rows = []
    for spec in specs:
        grid = evaluate(c, spec, ks, 61000, 4)
        grid["spec"] = spec
        grid["pareto"] = front(
            grid,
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
        rows.append(grid)
        winner, comp = select(grid)
        cfg[spec] = {
            "algorithm": winner.algorithm,
            "k": int(winner.k),
            "compromise": bool(comp),
        }
        save(out / "grid.csv", pd.concat(rows))
    (out / "lock.json").write_text(json.dumps(cfg, indent=2))
    print(key, cfg, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tables")
    parser.add_argument("keys", nargs="*", default=KEYS)
    args = parser.parse_args()
    for key in args.keys:
        run(args.tables, key)
