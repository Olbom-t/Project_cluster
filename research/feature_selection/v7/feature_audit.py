"""Post-lock descriptive evidence for every feature including those outside the shortlist."""

import json, sys
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from resolution import (
    ROOT,
    MODELS,
    read_data,
    old,
    stage_a,
    panels,
    dist,
    fit,
    overlap,
    seed,
    eps,
    write,
)


def run(tables, key):
    out = ROOT / "results" / key
    lock = json.loads((out / "lock.json").read_text())
    f, c, p, names = read_data(tables, key)
    tr, te = panels(len(c))
    v = c.sum(1)
    ident = tuple(lock["specs"]["full"]["modes"]["balanced"])
    d = p.shape[1]
    screened = pd.read_csv(out / "screen.csv").set_index("spec")
    base = {}
    summ = {}
    F = dist(p[te])
    iu = np.triu_indices(len(te), 1)
    for s in screened.index:
        D = dist(p[te], s)
        y, md = fit(D, ident)
        q, *_ = old.quality(F, y, md)
        summ[s] = dict(
            q95=q["q95"],
            sil=q["sil"],
            own=q["own"],
            loss99=np.quantile(F[iu] - D[iu], 0.99),
        )
        base[s] = y
    for m in MODELS:
        draws = {s: [] for s in screened.index}
        for rep in range(16):
            q = stage_a.shares(stage_a.draw(c[te], seed(3381000, m, rep), m))
            for s, y in base.items():
                z, _ = fit(dist(q, s), ident)
                draws[s].append(overlap(y, z)[0])
        for s, x in draws.items():
            delta = np.array(x) - np.array(draws["full"])
            summ[s]["delta_" + m] = delta.mean()
            summ[s]["se_" + m] = np.std(delta, ddof=1) / np.sqrt(len(delta))
    rows = []
    for j, name in enumerate(names):
        l = lock["partners"][j]
        mode_pool = old.maskid("pool", [j, l])
        other = np.delete(p, j, axis=1)
        mass = other.sum(1)
        closed = np.divide(
            other,
            mass[:, None],
            out=np.full_like(other, 1 / (d - 1)),
            where=mass[:, None] > 0,
        )
        y, md = fit(dist(closed[tr]), ident)
        z = cdist(closed[te], closed[tr][md], "cityblock").argmin(1)
        means = np.bincount(y, weights=p[tr, j]) / np.bincount(y)
        denom = ((p[te, j] - p[tr, j].mean()) ** 2).sum()

        def r2(err, ss):
            return 1 - np.sum(err**2) / ss if ss > 0 else np.nan

        ab = p[:, j] + p[:, l]
        r = p[tr, j].sum() / ab[tr].sum() if ab[tr].sum() > 0 else 0.5
        h = np.maximum(1, np.rint(0.95 * v))
        mv = p[:, j] * (1 - p[:, j]) / h
        row = dict(
            j=j + 1,
            name=name,
            partner=l + 1,
            partner_name=names[l],
            share=p[:, j].mean(),
            zeros=np.mean(p[:, j] == 0),
            V=p[:, j].var(),
            hyper_var=np.mean(mv * (v - h) / np.maximum(v - 1, 1)),
            multi_var=mv.mean(),
            type_R2=r2(p[te, j] - means[z], denom),
            pair_R2=r2(p[te, j] - ab[te] * r, denom),
            reverse_R2=r2(
                p[te, l] - ab[te] * (1 - r), ((p[te, l] - p[tr, l].mean()) ** 2).sum()
            ),
        )
        for op, s in [("drop", old.maskid("drop", [j])), ("pool", mode_pool)]:
            row[op + "_spec"] = s
            row[op + "_shortlisted"] = s in lock["specs"]
            for m in MODELS:
                row[op + "_train_" + m] = screened.loc[s, "delta_" + m]
                row[op + "_hold_" + m] = summ[s]["delta_" + m]
                row[op + "_se_" + m] = summ[s]["se_" + m]
            row[op + "_delta_q95"] = summ[s]["q95"] - summ["full"]["q95"]
            row[op + "_loss99"] = summ[s]["loss99"]
        rows.append(row)
    write(out, "feature_audit", rows)


if __name__ == "__main__":
    for k in sys.argv[2:]:
        run(sys.argv[1], k)
