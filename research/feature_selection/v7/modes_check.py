"""Full-profile geometry of all frozen priority modes on all precincts."""

import json, sys, time
import numpy as np
import pandas as pd
from resolution import (
    ROOT,
    P,
    MODELS,
    old,
    stage_a,
    read_data,
    panels,
    dist,
    fit,
    overlap,
    seed,
    peerweak,
    lower,
    write,
)


def run(tables, key):
    out = ROOT / "results" / key
    cfg = json.loads((out / "lock.json").read_text())
    _, c, p, _ = read_data(tables, key)
    F = dist(p)
    choices = cfg["specs"]["full"]["modes"]
    cached = {}
    if (out / "all_summary.csv").exists():
        base = (
            pd.read_csv(out / "all_summary.csv")
            .query("mode=='adaptive' and spec=='full'")
            .iloc[0]
        )
        cached[(base.algorithm, int(base.k))] = {
            i: base[i]
            for i in [
                "q95",
                "large_q95",
                "largest",
                "hyper",
                "multi",
                "peerweak_hyper",
                "peerweak_multi",
                "large_Jlow_hyper",
                "large_Jlow_multi",
            ]
        }
    missing = set(map(tuple, choices.values())) - set(cached)
    if missing:
        refs = {ident: fit(F, ident) for ident in missing}
        for ident, (y, m) in refs.items():
            q, g, *_ = old.quality(F, y, m)
            big = max(g, key=lambda x: x["n"])
            cached[ident] = dict(
                q95=q["q95"], large_q95=big["q95"], largest=big["n"] / len(c)
            )
        for model in MODELS:
            logs = {ident: [] for ident in refs}
            for r in range(P["fixed_repeats"]):
                q = stage_a.shares(
                    stage_a.draw(c, seed(P["seeds"]["whole"], model, r), model)
                )
                D = dist(q)
                for ident, (y, m) in refs.items():
                    z, _ = fit(D, ident)
                    logs[ident].append(overlap(y, z))
            for ident, d in logs.items():
                aa, pj, gj = map(np.stack, zip(*d))
                big = np.bincount(refs[ident][0]).argmax()
                cached[ident].update(
                    {
                        model: aa.mean(),
                        "peerweak_" + model: peerweak(pj),
                        "large_Jlow_" + model: lower(gj[:, big]),
                    }
                )
    rows = [
        dict(mode=mode, algorithm=ident[0], k=ident[1], **cached[tuple(ident)])
        for mode, ident in choices.items()
    ]
    write(out, "priority_modes", rows)


if __name__ == "__main__":
    for k in sys.argv[2:]:
        run(sys.argv[1], k)
