"""Reconstruct the historical decision using its saved discovery and confirmation draws."""

import sys, json
import numpy as np
import pandas as pd
from model import KEYS, old, path, save


def run(key):
    source = old.ROOT / "results" / key
    legacy = json.loads((source / "locked.json").read_text())
    grid = pd.read_csv(source / "grid.csv")
    draws = pd.read_csv(source / "grid_repeats.csv").pivot(
        index="rep", columns=["algorithm", "k"], values="ari"
    )
    relax = []
    pre = []
    for radius in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.85]:
        eligible = grid[
            (grid.compression <= radius)
            & ~grid.giant
            & (grid.tiny <= 0.05)
            & (grid.sil > 0)
        ]
        fallback = eligible.empty
        if fallback:
            eligible = grid
        best = eligible.loc[eligible.ari.idxmax()]
        admitted = []
        for r in eligible.itertuples():
            diff = draws[best.algorithm, best.k] - draws[r.algorithm, r.k]
            if diff.mean() <= diff.sem() + 1e-12:
                admitted.append(r)
        w = min(admitted, key=lambda r: (r.k, -r.sil, r.algorithm))
        relax.append(
            dict(
                radius=radius,
                algorithm=w.algorithm,
                k=w.k,
                ari=w.ari,
                compromise=fallback,
            )
        )
        if radius == 0.5:
            assert w.k == legacy["k"] and w.algorithm == legacy["algorithm"]
    opts = pd.read_csv(source / "options.csv")
    base = opts.query("spec=='full'").iloc[0]
    assert np.array_equal(old.allowed(opts, base), opts.admissible)
    for mode, reported in zip(["drop", "pool"], legacy["targets"][1:3]):
        z = opts[opts.spec.str.startswith(mode)]
        ok = z[z.admissible & z.pareto & (z.ari >= base.ari + 0.02)]
        w = (
            ok.sort_values(["dim", "ari", "own"], ascending=[True, False, True]).iloc[0]
            if len(ok)
            else z.sort_values(
                ["admissible", "ari", "own"], ascending=[False, False, True]
            ).iloc[0]
        )
        assert w.spec == reported
        for t in [0.005, 0.01, 0.02, 0.05]:
            cut = z[z.loss99 > t]
            pre.append(
                dict(
                    mode=mode,
                    loss99_limit=t,
                    n=len(z),
                    discarded=len(cut),
                    discarded_with_gain=(cut.ari >= base.ari + 0.02).sum(),
                    discarded_geometry_and_gain=(
                        cut.admissible & (cut.ari >= base.ari + 0.02)
                    ).sum(),
                )
            )
    dec = pd.read_csv(source / "decisions.csv").set_index("spec")
    variation = []
    for gain in [0, 0.01, 0.02, 0.04]:
        for tolerance in [0.5, 1.0, 2.0]:
            for s, r in dec.iterrows():
                if s == "full":
                    continue
                passes = []
                for phase in ["hold", "all"]:
                    z = pd.read_csv(source / (phase + "_comparison.csv")).set_index(
                        "spec"
                    )
                    v = z.loc[s]
                    f = z.loc["full"]
                    geom = (
                        v.own <= f.own + tolerance * min(0.005, 0.05 * f.own) + 1e-12
                        and v.q95 <= f.q95 + tolerance * 0.01
                        and v.sil >= f.sil - tolerance * 0.02
                        and not v.giant
                        and v.tiny <= 0.05
                    )
                    passed = (
                        geom
                        and r[phase + "_gain"] >= gain
                        and r[phase + "_lo"] > 0
                        and r[phase + "_multi_gain"] >= -0.02
                    )
                    if gain == 0.02 and tolerance == 1:
                        assert bool(passed) == bool(r[phase + "_pass"])
                    passes.append(passed)
                variation.append(
                    dict(gain=gain, tolerance=tolerance, spec=s, accepted=all(passes))
                )
    save(path(key) / "v5_resolution_audit.csv", relax)
    save(path(key) / "prefilter.csv", pre)
    save(path(key) / "v5_margin_audit.csv", variation)


if __name__ == "__main__":
    for key in KEYS:
        run(key)
