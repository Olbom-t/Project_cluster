"""Versioned selectors. Distances used for all quality tests are full-profile TV."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "v7"))
import resolution as v
from resolution import dist, fit, fit_grid, overlap, stage_a, old, MODELS, seed


def panels(n, mode):
    if mode == "C":
        return [np.arange(n)]
    first, second = v.panels(n)
    third = np.setdiff1d(np.arange(n), np.r_[first, second])
    third = np.sort(
        np.random.default_rng(84321).choice(third, len(first), replace=False)
    )
    return [first] if mode == "A" else [first, second, third]


def selection(c, s="full", mode="A", base=1100000, reps=32, grid=None):
    summaries = []
    for ix in panels(len(c), mode):
        a = c[ix]
        n = len(a)
        ks = [k for k in (grid or v.KS) if k <= n // 2]
        p = stage_a.shares(a)
        F = dist(p)
        u, w = np.triu_indices(n, 1)
        values = F[u, w]
        T = np.quantile(values, 0.95)
        folds = np.random.default_rng(7649).permutation(n) % 8
        rows = []
        jk = []
        labels = []
        largest = []
        ids = []
        for ident, (y, md) in fit_grid(F if s == "full" else dist(p, s), ks):
            sizes = np.bincount(y)
            g = sizes.argmax()
            same = y[u] == y[w]
            vals = values[same]
            rows.append(
                (
                    np.quantile(vals, 0.95),
                    np.quantile(values[same & (y[u] == g)], 0.95),
                    sizes[g] / n,
                )
            )
            jk.append(
                [
                    np.quantile(
                        vals[(folds[u[same]] != b) & (folds[w[same]] != b)], 0.95
                    )
                    for b in range(8)
                ]
            )
            labels.append(y)
            largest.append(g)
            ids.append(ident)
        score = np.empty((2, len(ids), reps))
        js = np.empty_like(score)
        peer = np.empty((*score.shape, n), np.float32)
        for h, m in enumerate(MODELS):
            for r in range(reps):
                q = stage_a.shares(stage_a.draw(a, seed(base, m, r), m))
                for j, (_, (y, _)) in enumerate(fit_grid(dist(q, s), ks)):
                    ari, pj, gj = overlap(labels[j], y)
                    score[h, j, r] = ari
                    js[h, j, r] = gj[largest[j]]
                    peer[h, j, r] = pj
        wins, z = v.choose(rows, np.array(jk), score, js, peer, T, ids)
        summaries.append(z)
    if len(summaries) == 1:
        return wins["balanced"]
    z = pd.concat(summaries)
    for col in ["rQ", "rS"]:
        z.loc[z[col] < 0, col] = len(ids)
    z = z.groupby(["algorithm", "k"], as_index=False)[
        ["violations", "rQ", "rS", "risk", "q95"]
    ].sum()
    z["worst"] = z[["rQ", "rS"]].max(axis=1)
    z["best"] = z[["rQ", "rS"]].min(axis=1)
    row = z.sort_values(
        ["violations", "worst", "best", "k", "risk", "q95", "algorithm"]
    ).iloc[0]
    return row.algorithm, int(row.k)


def assess(c, s, ident):
    p = stage_a.shares(c)
    F = dist(p)
    y, md = fit(F if s == "full" else dist(p, s), ident)
    metrics, groups, *_ = old.quality(F, y, md)
    return y, metrics, groups


def interval(a, alpha=0.025):
    a = np.array(a)
    mid = a.mean()
    err = t.ppf(1 - alpha, len(a) - 1) * a.std(ddof=1) / np.sqrt(len(a))
    return float(mid - err), float(mid + err)


def sampled_pairs(n):
    if n * (n - 1) // 2 <= 100000:
        return np.triu_indices(n, 1)
    rng = np.random.default_rng(834451)
    a = rng.integers(n, size=100000)
    b = rng.integers(n - 1, size=len(a))
    return a, b + (b >= a)


def candidates(c):
    p = stage_a.shares(c)
    a, b = sampled_pairs(len(c))
    delta = p[a] - p[b]
    rows = []
    for j in range(p.shape[1]):
        for l in range(j + 1, p.shape[1]):
            loss = (
                abs(delta[:, j]) + abs(delta[:, l]) - abs(delta[:, j] + delta[:, l])
            ) / 2
            mass = p[:, j] + p[:, l]
            ratio = p[:, j].mean() / max(mass.mean(), 1e-15)
            err = np.mean((p[:, j] - ratio * mass) ** 2) / max(
                min(p[:, j].var(), p[:, l].var()), 1e-15
            )
            rows.append(
                dict(
                    spec=old.maskid("pool", [j, l]),
                    loss99=np.quantile(loss, 0.99),
                    reconstruction=err,
                )
            )
    return pd.DataFrame(rows).sort_values(["loss99", "reconstruction", "spec"])


def profile(c, s, ident):
    p = stage_a.shares(c)
    F = dist(p)
    D = F if s == "full" else dist(p, s)
    y, md = fit(D, ident)
    metrics, groups, own, gap, sil = old.quality(F, y, md)
    ii, jj = np.triu_indices(len(c), 1)
    eq = y[ii] == y[jj]
    u = ii[eq]
    w = jj[eq]
    values = F[u, w]
    fold = np.random.default_rng(7649).permutation(len(c)) % 8
    blocks = []
    for b in range(8):
        keep = fold != b
        vv = values[keep[u] & keep[w]]
        blocks.append([np.quantile(vv, 0.95), own[keep].mean(), -sil[keep].mean()])
    loss = np.quantile(F[ii, jj] - D[ii, jj], 0.99) if s != "full" else 0.0
    return y, metrics, np.array(blocks), loss


def compare(c, s, ident, base=8800000, reps=32, scale=1):
    y, q, jk, _ = profile(c, "full", ident)
    z, tq, jt, loss = profile(c, s, ident)
    vals = np.array([tq["q95"] - q["q95"], tq["own"] - q["own"], q["sil"] - tq["sil"]])
    geo_hi = vals + t.ppf(1 - 0.05 / 5, 7) * np.sqrt(7) * (jt - jk).std(axis=0)
    margins = (
        np.array([v.eps(q["q95"]), min(0.005, 0.05 * max(q["own"], 0.02)), 0.02])
        * scale
    )
    row = dict(
        spec=s,
        loss99=loss,
        q95=tq["q95"],
        base_q95=q["q95"],
        sil=tq["sil"],
        geometry=bool(np.all(geo_hi <= margins + 1e-12)),
        gain=False,
    )
    for i, name in enumerate(["q95", "own", "sil_loss"]):
        row["upper_" + name] = geo_hi[i]
        row["budget_" + name] = margins[i]
    for m in MODELS:
        delta = []
        both = []
        for r in range(reps):
            p = stage_a.shares(stage_a.draw(c, seed(base, m, r), m))
            a, _ = fit(dist(p), ident)
            b, _ = fit(dist(p, s), ident)
            av = overlap(y, a)[0]
            bv = overlap(z, b)[0]
            delta.append(bv - av)
            both.append((av, bv))
        lo, hi = interval(delta, 0.05 / 5)
        avg = np.mean(delta)
        row.update(
            {
                m + "_lo": lo,
                m + "_hi": hi,
                m + "_delta": avg,
                m + "_full": np.mean(both, axis=0)[0],
                m + "_alt": np.mean(both, axis=0)[1],
            }
        )
        row["gain"] |= bool(lo > 0 and avg >= 0.02)
    row["minimal"] = bool(
        row["geometry"]
        and loss <= 0.02 * scale + 1e-12
        and min(row[m + "_lo"] for m in MODELS) >= -0.02 * scale - 1e-12
    )
    row["conservative"] = bool(row["minimal"] and row["gain"])
    return row


def select_features(c, ident, reps=32, base=8800000):
    tr, hold = v.panels(len(c))
    cs = candidates(c[tr])
    s = cs.iloc[0].spec
    checks = [
        compare(c[ix], s, ident, base + off, reps)
        for ix, off in [(hold, 0), (np.arange(len(c)), 10000)]
    ]
    return s if all(z["minimal"] for z in checks) else "full", cs, checks
