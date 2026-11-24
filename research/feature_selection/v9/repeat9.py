"""Rerun all three search stages; evaluate different representations on a common file."""

import sys
import numpy as np, pandas as pd
from scipy.stats import t
from generators import sample
from selection9 import (
    run,
    stage_a,
    seed,
    dist,
    fit,
    overlap,
    geometry,
    quick,
    project,
    t as student,
)
from search import ROOT, v, MODELS, name, coords, atom
from pilot import tables


def selected(out):
    r = (
        out["decisions"]
        .query('mode=="adaptive" and direction=="cluster" and strict==False')
        .iloc[0]
    )
    return r.s, r.alg, r.k


def equivalence(c, a, b, base_seed=55000000):
    # Bidirectional paired tests. Fix both deployed representations and their settings
    # and evaluate them on the SAME original counts to remove the outer perturbation.
    if a == b:
        return dict(equivalent=True, eqARI=1.0, metric_delta=0.0, eq_reason="identical")
    p = stage_a.shares(c)
    F = dist(p)
    refs = []
    diff = []
    folds = np.random.default_rng(62004).permutation(len(c)) % 8
    for s, alg, k in [a, b]:
        D = dist(project(p, s))
        z, md = fit(D, (alg, k))
        refs.append((z, md, D))
    yy, mm, _ = refs[0]
    thr = quick(F, yy, mm)
    thr += v.eps(thr)
    for z, md, _ in refs:
        diff.append(geometry(F, z, md, thr, folds))
    (val, jk), (val2, jk2) = diff
    harm = abs(val - val2) + t.ppf(0.95, 7) * np.sqrt(7) * (jk - jk2).std(0)
    tol = np.minimum(
        [
            v.eps(val[0]),
            min(0.005, 0.05 * max(val[1], 0.02)),
            0.02,
            v.eps(val[3]),
            v.eps(val[4]),
            0.02,
        ],
        [
            v.eps(val2[0]),
            min(0.005, 0.05 * max(val2[1], 0.02)),
            0.02,
            v.eps(val2[3]),
            v.eps(val2[4]),
            0.02,
        ],
    )
    reasons = []
    if not np.all(harm <= tol + 1e-12):
        reasons.append("geometry")
    ii = np.triu_indices(len(c), 1)
    deform = np.quantile(abs(refs[0][2][ii] - refs[1][2][ii]), 0.99)
    for m in MODELS:
        obs = []
        for j in range(16):
            q = stage_a.shares(stage_a.draw(c, seed(base_seed, m, j), m))
            pair = []
            for (s, alg, k), (z, _, _) in zip([a, b], refs):
                zz, _ = fit(dist(project(q, s)), (alg, k))
                ar, pe, _ = overlap(z, zz)
                ma, _ = v.old.align(z, zz)
                pair.append(np.array([ar, np.nan_to_num(pe).mean(), ma.mean()]))
            obs.append(pair[0] - pair[1])
        obs = np.array(obs)
        hi = abs(obs.mean(0)) + t.ppf(0.95, 15) * obs.std(0, ddof=1) / 4
        if max(hi) > 0.02 + 1e-12:
            reasons.append(m)
    return dict(
        equivalent=not reasons,
        eqARI=overlap(refs[0][0], refs[1][0])[0],
        metric_delta=deform,
        eq_reason=",".join(reasons) or "paired_TOST",
    )


def repeat(c, key, orig, base_z):
    anchor = c.shape[1] - 1
    z = fit(dist(project(stage_a.shares(c), orig[0])), orig[1:])[0]
    rows = []
    cache = {}
    for h, m in enumerate(MODELS):
        for i in range(2):
            x = stage_a.draw(c, seed(31000000, m, i), m)
            out = run(x, offset=60000 + h * 10000 + i * 2000, export_curve=False)
            choice = selected(out)
            zz = out["labels"][choice]
            b = out["base"]
            full_z = out["labels"][b]
            if choice not in cache:
                cache[choice] = equivalence(c, orig, choice)
            ar = overlap(z, zz)[0]
            baseline = overlap(base_z, full_z)[0]
            fixed = fit(dist(project(stage_a.shares(x), orig[0])), orig[1:])[0]
            rows.append(
                dict(
                    key=key,
                    model=m,
                    rep=i,
                    original=name(orig[0]),
                    s=name(choice[0]),
                    alg=choice[1],
                    k=choice[2],
                    same_set=orig[0] == choice[0],
                    same_config=orig == choice,
                    original_dim=coords(orig[0], c.shape[1]),
                    dim=coords(choice[0], c.shape[1]),
                    reduced=coords(choice[0], c.shape[1]) < anchor,
                    ari_pipeline=ar,
                    ari_fixed=overlap(z, fixed)[0],
                    ari_full_pipeline=baseline,
                    delta_utility=ar - baseline,
                    **cache[choice],
                )
            )
    path = ROOT / "results" / "outer"
    path.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(path / (key + ".csv"), index=False)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        if key.startswith("S"):
            sc, rep = map(int, key[1:].split("_"))
            c, _, _ = sample(sc, rep)
            out = run(c, export_curve=False)
            orig = selected(out)
            base_z = out["labels"][out["base"]]
        else:
            _, c, _, _ = v.read_data(tables, key)
            folder = ROOT / "results" / key
            row = (
                pd.read_csv(folder / "decisions.csv")
                .query('mode=="adaptive" and strict==False and direction=="cluster"')
                .iloc[0]
            )
            orig = tuple(map(int, str(row.s).split("."))), row.alg, int(row.k)
            b = pd.read_csv(folder / "metrics.csv", dtype={"s": str})
            b = b[b.s == name(atom(c.shape[1]))].iloc[0]
            base_z = fit(dist(stage_a.shares(c)), (b.alg, int(b.k)))[0]
        repeat(c, key, orig, base_z)
        print(key, flush=True)
