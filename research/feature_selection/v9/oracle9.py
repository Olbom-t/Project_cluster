"""Post-lock diagnostics. Results from here never feed back into a primary choice."""

from pathlib import Path
import itertools
import json
import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.metrics import adjusted_rand_score
from generators import sample
from search import (
    ROOT,
    atom,
    name,
    project,
    v,
    coords,
    expand,
    MODELS,
    stage_a,
    dist,
    fit,
    seed,
    overlap,
)
from selection9 import quick, geometry
from pilot import tables


def probe(c, truth, s, ident, reference, alpha, draw_base=61000000, reps=24):
    p = stage_a.shares(c)
    d = c.shape[1]
    F = dist(p)
    D = dist(project(p, s))
    base, mb = fit(F, reference)
    new, mn = fit(D, ident)
    threshold = quick(F, base, mb)
    threshold += v.eps(threshold)
    folds = np.random.default_rng(62004).permutation(len(c)) % 8
    q, j0 = geometry(F, base, mb, threshold, folds)
    a, j1 = geometry(F, new, mn, threshold, folds)
    hi = a - q + t.ppf(1 - alpha, 7) * np.sqrt(7) * (j1 - j0).std(0)
    budgets = np.array(
        [
            v.eps(q[0]),
            min(0.005, 0.05 * max(q[1], 0.02)),
            0.02,
            v.eps(q[3]),
            v.eps(q[4]),
            0.02,
        ]
    )
    fails = [
        label
        for label, fail in zip(
            ["Q95", "own", "sil", "large", "worst", "coverage"], hi > budgets + 1e-12
        )
        if fail
    ]
    ii = np.triu_indices(len(c), 1)
    row = dict(
        s=name(s),
        algorithm=ident[0],
        k=ident[1],
        base_algorithm=reference[0],
        base_k=reference[1],
        geom_fail=",".join(fails),
        loss99=np.quantile(F[ii] - D[ii], 0.99),
        Q=a[0],
        base_Q=q[0],
        truth=adjusted_rand_score(truth, new) if truth is not None else np.nan,
        base_truth=adjusted_rand_score(truth, base) if truth is not None else np.nan,
    )
    for model in MODELS:
        observations = []
        for r in range(reps):
            x = stage_a.shares(stage_a.draw(c, seed(draw_base, model, r), model))
            pair = []
            for u, z, pars in [(x, base, reference), (project(x, s), new, ident)]:
                zz, _ = fit(dist(u), pars)
                ar, pe, _ = overlap(z, zz)
                ma, _ = v.old.align(z, zz)
                pair.append(np.array([ar, np.nan_to_num(pe).mean(), ma.mean()]))
            observations.append(pair)
        obs = np.array(observations)
        delta = obs[:, 1] - obs[:, 0]
        lo = delta.mean(0) - t.ppf(1 - alpha, len(delta) - 1) * delta.std(
            0, ddof=1
        ) / np.sqrt(len(delta))
        row.update(
            {
                model: obs[:, 1, 0].mean(),
                "base_" + model: obs[:, 0, 0].mean(),
                "lo_" + model: lo[0],
                "lo_peer_" + model: lo[1],
                "lo_label_" + model: lo[2],
            }
        )
        if np.min(lo) < -0.02 - 1e-12:
            fails.append(model)
    row["failed"] = ",".join(fails)
    row["cluster_pass"] = not fails
    row["geometry_pass"] = not fails and row["loss99"] <= 0.02 + 1e-12
    return row


def synth():
    rows = []
    folder = ROOT / "results" / "synthetic"
    for sc in [2, 3, 4, 6, 7, 8, 9, 10, 13]:
        for rep in range(12):
            c, y, target = sample(sc, rep)
            d = c.shape[1]
            if not target:
                target = [(2, 3)]
            full = atom(d)
            blocks = tuple(
                sorted(
                    [sum(1 << j for j in block) for block in target]
                    + [b for j, b in enumerate(full) if all(j not in a for a in target)]
                )
            )
            original = pd.read_csv(folder / f"case_{sc}_{rep}.csv", dtype={"s": str})
            base = original[original.method == "full"].iloc[0]
            choice = original[original.method == "9_adaptive_cluster_NI"].iloc[0]
            metrics = pd.read_csv(folder / f"checks_{sc}_{rep}.csv", dtype={"s": str})
            lock = metrics[metrics.s == name(blocks)]
            row = probe(
                c,
                y,
                blocks,
                (base.algorithm, int(base.k)),
                (base.algorithm, int(base.k)),
                metrics.alpha.iloc[0],
            )
            rows.append(
                dict(
                    sc=sc,
                    rep=rep,
                    original_choice=choice.s,
                    finalist=bool(lock.gate.any()),
                    selected=(choice.s == name(blocks)),
                    **row,
                )
            )
    pd.DataFrame(rows).to_csv(ROOT / "results" / "oracle.csv", index=False)


def real():
    rows = []
    for key in ["09", "11", "12"]:
        _, c, p, names = v.read_data(tables, key)
        d = p.shape[1]
        full = atom(d)
        folder = ROOT / "results" / key
        metrics = pd.read_csv(folder / "metrics.csv", dtype={"s": str})
        b = metrics[metrics.s == name(full)].iloc[0]
        base = (b.alg, int(b.k))
        choice = (
            pd.read_csv(folder / "decisions.csv", dtype={"s": str})
            .query('mode=="adaptive" and direction=="cluster" and strict==False')
            .iloc[0]
        )
        s = tuple(map(int, choice.s.split(".")))
        ident = (choice.alg, int(choice.k))
        if key == "11":
            u = tuple(
                sorted(
                    [a for i, a in enumerate(full) if i not in (7, 10)]
                    + [full[7] + full[10]]
                )
            )
            jobs = [
                ("pair8_at_original", u, ("medoids", 3), ("medoids", 3)),
                ("pair8_at_current", u, base, base),
            ]
        else:
            related = (
                list(expand(s))
                if sum(s) == sum(full)
                else [tuple(b for b in s if b != a) for a in s]
            )
            jobs = [("matched_resolution", s, ident, ident)] + [
                ("one_more", u, ident, base) for u in related
            ]
        for tag, u, pars, ref in jobs:
            rows.append(
                dict(
                    key=key, probe=tag, **probe(c, None, u, pars, ref, 0.05 / len(jobs))
                )
            )
    pd.DataFrame(rows).to_csv(ROOT / "results" / "local.csv", index=False)


if __name__ == "__main__":
    synth()
    real()
