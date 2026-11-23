"""Frozen stage-B rule. One input is a single audited precinct count table."""

import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from scipy.stats import t
from numba import njit

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent / "v6"))
import model as stage_a

old = stage_a.old
P = json.loads((ROOT / "protocol.json").read_text())
KS = P["k"]
MODELS = ["hyper", "multi"]
MODES = ["balanced", "homogeneity", "stability"]


@njit(cache=True)
def assign(D, md):
    y = np.empty(len(D), np.int64)
    for i in range(len(D)):
        g = 0
        for j in range(1, len(md)):
            if D[i, md[j]] < D[i, md[g]]:
                g = j
        y[i] = g
    for j in range(len(md)):
        y[md[j]] = j
    return y


@njit(cache=True)
def centers(D, y, k):
    counts = np.bincount(y, minlength=k)
    starts = np.empty(k + 1, np.int64)
    starts[0] = 0
    for g in range(k):
        starts[g + 1] = starts[g] + counts[g]
    order = np.empty(len(y), np.int64)
    ptr = starts.copy()
    for i in range(len(y)):
        g = y[i]
        order[ptr[g]] = i
        ptr[g] += 1
    md = np.empty(k, np.int64)
    cost = np.zeros(len(y))
    for g in range(k):
        best = order[starts[g]]
        for u in range(starts[g], starts[g + 1]):
            i = order[u]
            s = 0.0
            for v in range(starts[g], starts[g + 1]):
                s += D[i, order[v]]
            cost[i] = s
            if s < cost[best]:
                best = i
        md[g] = best
    return md, cost


@njit(cache=True)
def initial(D, k):
    n = len(D)
    s = np.zeros(n)
    for i in range(n):
        for j in range(n):
            s[i] += D[i, j]
    md = np.empty(k, np.int64)
    md[0] = s.argmin()
    nearest = D[md[0]].copy()
    for g in range(1, k):
        nearest[md[g - 1]] = -1
        md[g] = nearest.argmax()
        nearest = np.minimum(nearest, D[md[g]])
    return md


@njit(cache=True)
def alternate(D, md):
    md = md.copy()
    while True:
        y = assign(D, md)
        updated, cost = centers(D, y, len(md))
        changed = False
        for j in range(len(md)):
            if cost[updated[j]] + 1e-12 < cost[md[j]]:
                md[j] = updated[j]
                changed = True
        if not changed:
            return y, md


@njit(cache=True)
def branch_medoids(D, tree, k):
    n = len(D)
    parent = np.arange(2 * n)
    for i in range(n - k):
        parent[tree[i, 0]] = n + i
        parent[tree[i, 1]] = n + i
    for i in range(2 * n - 1, -1, -1):
        parent[i] = parent[parent[i]]
    labels = np.empty(n, np.int64)
    code = np.full(2 * n, -1, np.int64)
    next_id = 0
    for i in range(n):
        r = parent[i]
        if code[r] < 0:
            code[r] = next_id
            next_id += 1
        labels[i] = code[r]
    md, _ = centers(D, labels, k)
    return assign(D, md), md


def fit_grid(D, ks=KS, algorithms=("medoids", "hierarchy")):
    if "medoids" in algorithms:
        start = initial(D, max(ks))
        for k in ks:
            yield ("medoids", k), alternate(D, start[:k])
    if "hierarchy" in algorithms:
        tree = linkage(squareform(D, checks=False), method="average")[:, :2].astype(
            np.int64
        )
        for k in ks:
            yield ("hierarchy", k), branch_medoids(D, tree, k)


def fit(D, ident):
    a, k = ident
    return next(fit_grid(D, [k], [a]))[1]


@njit(cache=True)
def overlap(y, z):
    a = y.max() + 1
    b = z.max() + 1
    ct = np.zeros((a, b), np.int64)
    r = np.zeros(a, np.int64)
    c = np.zeros(b, np.int64)
    for i in range(len(y)):
        ct[y[i], z[i]] += 1
        r[y[i]] += 1
        c[z[i]] += 1
    ss = 0.0
    groups = np.zeros(a)
    for i in range(a):
        for j in range(b):
            v = ct[i, j]
            ss += v * (v - 1)
            groups[i] = max(groups[i], v / (r[i] + c[j] - v))
    t1 = np.sum(r * (r - 1))
    t2 = np.sum(c * (c - 1))
    expected = t1 * float(t2) / (len(y) * (len(y) - 1))
    den = (t1 + t2) * 0.5 - expected
    ari = (ss - expected) / den if den else 1.0
    peers = np.empty(len(y))
    for l in range(len(y)):
        i = y[l]
        j = z[l]
        v = ct[i, j]
        u = r[i] + c[j] - v - 1
        peers[l] = (v - 1) / u if u else np.nan
    return ari, peers, groups


def panels(n):
    perm = np.random.default_rng(P["split_seed"]).permutation(n)
    m = min(n // 3, P["panel_limit"])
    return np.sort(perm[:m]), np.sort(perm[m : 2 * m])


def project(p, s):
    return p if s == "full" else stage_a.project(p, s)


def dist(p, s="full"):
    return old.dist(project(p, s))


def seed(base, model, rep):
    return base + 10000000 * int(model == "multi") + rep


def eps(global_q):
    return min(0.01, 0.10 * max(global_q, 0.05))


def peerweak(values):
    # All-undefined precincts count against the structural admissibility gate.
    ok = np.isfinite(values)
    means = np.divide(
        np.nansum(values, 0),
        ok.sum(0),
        out=np.zeros(values.shape[1]),
        where=ok.sum(0) > 0,
    )
    return float(np.mean(means < 0.5))


def lower(x):
    return max(
        0.0, x.mean() - t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    )


def choose(rows, jack, scores, largest_j, peer, global_q, ids):
    n = len(ids)
    R = scores.shape[-1]
    e = eps(global_q)
    rng = np.random.default_rng(P["seeds"]["bootstrap"])
    w = rng.multinomial(R, np.full(R, 1 / R), (2, 1500)) / R
    boots = np.minimum(scores[0] @ w[0].T, scores[1] @ w[1].T)
    summary = []
    for i, ident in enumerate(ids):
        q, lq, s = rows[i]
        H, M = scores[:, i, :].mean(1)
        lj = min(lower(largest_j[h, i]) for h in range(2))
        weak = [peerweak(peer[h, i]) for h in range(2)]
        violations = (
            int(lq > 0.05 and lq > global_q - e) + int(lj < 0.5) + int(max(weak) > 0.5)
        )
        summary.append(
            dict(
                algorithm=ident[0],
                k=ident[1],
                q95=q,
                large_q95=lq,
                largest=s,
                H=H,
                M=M,
                S=min(H, M),
                weak_H=weak[0],
                weak_M=weak[1],
                large_J_lower=lj,
                violations=violations,
                risk=s * (1 - lj),
            )
        )
    z = pd.DataFrame(summary)
    use = np.flatnonzero(z.violations.to_numpy() == z.violations.min())
    z["rQ"] = -1
    z["rS"] = -1
    for i in use:
        diff = jack[i] - jack[use]
        se = np.sqrt(7.0) * diff.std(axis=1)
        qgain = z.q95[i] - z.q95.to_numpy()[use]
        z.loc[i, "rQ"] = int(((qgain > e) & (qgain > t.ppf(0.95, 7) * se)).sum())
        sb = boots[use] - boots[i]
        z.loc[i, "rS"] = int(
            (
                (z.S.to_numpy()[use] - z.S[i] > 0.02)
                & (np.quantile(sb, 0.05, axis=1) > 0)
            ).sum()
        )
    z["worst_rank"] = z[["rQ", "rS"]].max(axis=1)
    z["best_rank"] = z[["rQ", "rS"]].min(axis=1)
    ranking = {
        "balanced": ["worst_rank", "best_rank"],
        "homogeneity": ["rQ", "rS"],
        "stability": ["rS", "rQ"],
    }
    winners = {}
    for mode, keys in ranking.items():
        r = z.loc[use].sort_values(keys + ["k", "risk", "q95", "algorithm"]).iloc[0]
        winners[mode] = (r.algorithm, int(r.k))
    return winners, z


def search(c, s, base, detail=False):
    p = stage_a.shares(c)
    n = len(c)
    F = dist(p)
    left, right = np.triu_indices(n, 1)
    values = F[left, right]
    T = np.quantile(values, 0.95)
    folds = np.random.default_rng(7649).permutation(n) % 8
    baseline = {}
    rows = []
    jk = []
    gids = []
    for ident, (y, md) in fit_grid(F if s == "full" else dist(p, s)):
        size = np.bincount(y)
        g = size.argmax()
        use = y[left] == y[right]
        vals = values[use]
        ll = left[use]
        rr = right[use]
        jk.append(
            [
                np.quantile(vals[(folds[ll] != b) & (folds[rr] != b)], 0.95)
                for b in range(8)
            ]
        )
        rows.append(
            (np.quantile(vals, 0.95), np.quantile(vals[y[ll] == g], 0.95), size[g] / n)
        )
        baseline[ident] = y
        gids.append(g)
    ids = list(baseline)
    K = len(ids)
    R = P["selection_repeats"]
    scores = np.empty((2, K, R))
    js = np.empty_like(scores)
    peer = np.empty((2, K, R, n), np.float32)
    for h, model in enumerate(MODELS):
        for r in range(R):
            q = stage_a.shares(stage_a.draw(c, seed(base, model, r), model))
            for i, (ident, (z, _)) in enumerate(fit_grid(dist(q, s))):
                ari, pj, gj = overlap(baseline[ident], z)
                scores[h, i, r] = ari
                js[h, i, r] = gj[gids[i]]
                peer[h, i, r] = pj
    jack = np.array(jk)
    wins, z = choose(rows, jack, scores, js, peer, T, ids)
    if not detail:
        return wins["balanced"]
    halves = []
    for subset in [slice(0, R // 2), slice(R // 2, R)]:
        h, _ = choose(
            rows,
            jack,
            scores[:, :, subset],
            js[:, :, subset],
            peer[:, :, subset],
            T,
            ids,
        )
        halves.append(h["balanced"])
    return wins, z, halves


def read_data(tables, key):
    info = json.loads((ROOT.parent / "v4" / "results" / key / "input.json").read_text())
    from hashlib import sha256

    f = Path(tables) / info["file"]
    if sha256(f.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Changed working table")
    return old.read_file(f)


def write(out, name, data):
    pd.DataFrame(data).to_csv(out / (name + ".csv"), index=False, float_format="%.12g")
