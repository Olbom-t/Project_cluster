"""Post-hoc shared shortlist. Same candidates, samples, tests, margins and multiplicity."""

import sys
from pathlib import Path
import numpy as np, pandas as pd
from search import (
    ROOT,
    name,
    atom,
    coords,
    stage_a,
    fit,
    dist,
    project,
    v,
    MODELS,
    seed,
    overlap,
)
from selection9 import make_plan, run
from generators import sample
from pilot import tables
from repeat9 import equivalence
from sklearn.metrics import adjusted_rand_score


def shared(metrics, finals, full, mode, direction):
    baseline = metrics[metrics.s == name(full)].iloc[0]
    keys = set(
        finals.loc[finals["mode"] == mode, ["s", "alg", "k"]].itertuples(
            index=False, name=None
        )
    )
    feasible = [
        r
        for r in metrics.itertuples()
        if (r.s, r.alg, r.k) in keys
        and r.geom
        and r.NI
        and (direction == "cluster" or r.loss99 <= 0.02 + 1e-12)
    ]
    if not feasible:
        return baseline
    return min(
        feasible,
        key=lambda r: (
            r.dim,
            r.k,
            -min(r.hyper, r.multi),
            r.Q95,
            tuple(map(int, str(r.s).split("."))),
            r.alg,
        ),
    )


def get_data(key):
    if key.startswith("S"):
        return sample(*map(int, key[1:].split("_")))
    _, c, _, _ = v.read_data(tables, key)
    return c, None, []


def read(key):
    c, y, targets = get_data(key)
    res = ROOT / "results"
    bits = atom(c.shape[1])
    if key.startswith("S"):
        m = pd.read_csv(
            res / "synthetic" / ("checks_" + key[1:] + ".csv"), dtype={"s": str}
        )
        _, _, _, _, f, _ = make_plan(c)
        f = f.copy()
        f["s"] = f.s.map(name)
    else:
        m = pd.read_csv(res / key / "metrics.csv", dtype={"s": str})
        f = pd.read_csv(res / key / "finals.csv", dtype={"s": str})
    return c, y, targets, m, f


def observe(key, external):
    c, y, targets, m, f = read(key)
    bits = atom(c.shape[1])
    rows = []
    folder = ROOT / "results" / "pool_check"
    folder.mkdir(exist_ok=True)
    for mode in ["fixed", "adaptive"]:
        for direction in ["geometry", "cluster"]:
            row = shared(m, f, bits, mode, direction)
            s = tuple(map(int, str(row.s).split(".")))
            alg = row.alg, int(row.k)
            Y = fit(dist(project(stage_a.shares(c), s)), alg)[0]
            blocks = [sum(1 << j for j in q) for q in targets]
            rows.append(
                dict(
                    key=key,
                    mode=mode,
                    direction=direction,
                    s=name(s),
                    dim=row.dim,
                    k=row.k,
                    algorithm=row.alg,
                    Q95=row.Q95,
                    loss99=row.loss99,
                    truth=adjusted_rand_score(y, Y) if y is not None else np.nan,
                    target_all=all(b in s for b in blocks) if blocks else np.nan,
                )
            )
            if mode == "adaptive" and direction == "cluster":
                initial = (s, *alg)
                start = Y
    pd.DataFrame(rows).to_csv(folder / (key + ".csv"), index=False)
    if not external:
        return
    base = m[m.s == name(bits)].iloc[0]
    base_y = fit(dist(stage_a.shares(c)), (base.alg, int(base.k)))[0]
    out = []
    cache = {}
    for h, model in enumerate(MODELS):
        for i in range(2):
            x = stage_a.draw(c, seed(31000000, model, i), model)
            z = run(x, offset=60000 + h * 10000 + i * 2000, export_curve=False)
            met = z["metrics"].copy()
            fin = z["finals"].copy()
            met["s"] = met.s.map(name)
            fin["s"] = fin.s.map(name)
            rr = shared(met, fin, bits, "adaptive", "cluster")
            ident = (tuple(map(int, str(rr.s).split("."))), rr.alg, int(rr.k))
            ar = overlap(start, z["labels"][ident])[0]
            af = overlap(base_y, z["labels"][z["base"]])[0]
            if ident not in cache:
                cache[ident] = equivalence(c, initial, ident)
            out.append(
                dict(
                    key=key,
                    model=model,
                    rep=i,
                    s=rr.s,
                    dim=rr.dim,
                    same_set=initial[0] == ident[0],
                    ari_pipeline=ar,
                    delta_utility=ar - af,
                    **cache[ident],
                )
            )
    pd.DataFrame(out).to_csv(folder / (key + "_external.csv"), index=False)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        external = key in ["09", "12"] or (
            key.startswith("S") and int(key.split("_")[1]) < 2
        )
        observe(key, external)
