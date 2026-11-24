"""Search numeric partitions and direct projections. Block masks are zero-based bits."""

import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from numba import njit

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "v8"))
from method import v, stage_a, fit, fit_grid, dist, overlap, MODELS, seed


def atom(d):
    return tuple(1 << j for j in range(d))


def union(s):
    return sum(s)


def merged(s, a, b):
    return tuple(sorted([v for v in s if v not in (a, b)] + [a | b]))


def name(s):
    return ".".join(map(str, s))


def coords(s, d):
    return min(len(s), d - 1) if sum(s) != (1 << d) - 1 else len(s) - 1


def project(p, s):
    return np.column_stack(
        [p[:, [j for j in range(p.shape[1]) if b >> j & 1]].sum(1) for b in s]
    )


def groups(s, d):
    return [[i + 1 for i in range(d) if b >> i & 1] for b in s]


def expand(s):
    for i, a in enumerate(s):
        for b in s[i + 1 :]:
            yield merged(s, a, b)


def parts(bits):
    if not bits:
        yield ()
        return
    a, *tail = bits
    for q in parts(tail):
        yield tuple(sorted((a,) + q))
        for b in q:
            yield tuple(sorted([x for x in q if x != b] + [a | b]))


@njit(cache=True)
def sums(bits, x):
    out = np.zeros((len(bits), x.shape[1]))
    for b in range(1, len(bits)):
        j = bits[b]
        out[b] = out[b ^ (1 << j)] + x[j]
    return out


@njit(cache=True)
def measures(S, values, anchor, noise, info, full):
    n = len(S)
    out = np.empty((n, 4))
    t = len(full)
    for i in range(n):
        d = np.zeros(t)
        gap = np.zeros(anchor.shape[1])
        err = 0.0
        risk = 0.0
        for b in S[i]:
            if not b:
                break
            d += values[b]
            gap += anchor[b]
            err += noise[b]
            risk += info[b]
        loss = np.sort(full - d)
        out[i, 0] = max(0.0, loss[int(np.ceil(0.99 * t)) - 1])
        out[i, 1] = np.mean(gap <= 0)
        out[i, 2] = err
        out[i, 3] = risk
    return out


def feature_stats(c, ident, y, md, F):
    p = stage_a.shares(c)
    d = p.shape[1]
    n = c.sum(1)
    h = np.maximum(1, np.rint(0.95 * n))
    rows = []
    for j in range(d):
        remain = np.delete(p, j, 1)
        tot = remain.sum(1)[:, None]
        closed = np.divide(
            remain, tot, out=np.full_like(remain, 1 / (d - 1)), where=tot > 0
        )
        # Cross-fit conditional prediction from other reclosed fractions.
        pred = np.empty(len(c))
        for k in range(3):
            tr = np.arange(len(c)) % 3 != k
            X = np.column_stack([np.ones(len(c)), closed])
            coef = np.linalg.lstsq(X[tr], p[tr, j], rcond=1e-8)[0]
            pred[~tr] = X[~tr] @ coef
        var = p[:, j].var()
        residual = np.mean((pred - p[:, j]) ** 2)
        bss = sum(
            np.mean(y == g) * (p[y == g, j].mean() - p[:, j].mean()) ** 2
            for g in np.unique(y)
        )
        zz, _ = fit(dist(remain), ident)
        base = np.quantile(F[np.triu(y[:, None] == y, 1)], 0.95)
        dq = np.quantile(F[np.triu(zz[:, None] == zz, 1)], 0.95) - base
        ari = []
        for m in MODELS:
            z = stage_a.shares(stage_a.draw(c, seed(414000, m, 0), m))
            ari.append(
                overlap(zz, fit(dist(np.delete(z, j, 1)), ident)[0])[0]
                - overlap(y, fit(dist(z), ident)[0])[0]
            )
        mv = p[:, j] * (1 - p[:, j]) / h
        rows.append(
            dict(
                j=j + 1,
                between=bss,
                within=var - bss,
                conditional_MSE=residual,
                conditional_R2=1 - residual / max(var, 1e-15),
                noise_H=(mv * (n - h) / np.maximum(1, n - 1)).mean(),
                noise_M=mv.mean(),
                ablation_Q95=dq,
                ablation_H=ari[0],
                ablation_M=ari[1],
            )
        )
    return pd.DataFrame(rows)


def screen(c, ident, limit=4):
    p = stage_a.shares(c)
    n, d = c.shape
    bits = atom(d)
    mask = (1 << d) - 1
    F = dist(p)
    y, md = fit(F, ident)
    fs = feature_stats(c, ident, y, md, F)
    rng = np.random.default_rng(42001)
    u = rng.integers(n, size=192)
    w = (u + rng.integers(1, n, size=len(u))) % n
    di = F[:, md].copy()
    di[np.arange(n), y] = np.inf
    other = md[di.argmin(1)]
    index = np.array([(b & -b).bit_length() - 1 for b in range(mask + 1)])

    def array(x):
        return sums(index, np.ascontiguousarray(x.T))

    values = np.abs(array(p[u] - p[w])) * 0.5
    full = values[list(bits)].sum(0)
    anchor = abs(array(p - p[other])) - abs(array(p - p[md[y]]))
    pp = array(p)
    h = np.maximum(1, np.rint(0.95 * c.sum(1)))
    noise = (pp * (1 - pp) / h).mean(1)
    # Priority for retaining individually predictive/conditionally unique components.
    # Rank max across protected properties, avoiding an arbitrary weighted sum.
    ranks = (
        pd.DataFrame(
            dict(
                signal=fs.between,
                unique=fs.conditional_MSE,
                harm=fs.ablation_Q95,
                H=-fs.ablation_H,
                M=-fs.ablation_M,
            )
        )
        .rank(pct=True)
        .max(axis=1)
        .to_numpy()
    )
    info = np.zeros(mask + 1)
    for j, b in enumerate(bits):
        info[b] = -ranks[j]
    # Within-block unexplained variance of original coordinates after reconstruction from the block.
    for j, b in enumerate(bits):
        idx = np.flatnonzero(
            ((np.arange(mask + 1) & b) > 0) & (np.arange(mask + 1) != b)
        )
        for chunks in np.array_split(idx, max(1, len(idx) // 512)):
            if not len(chunks):
                continue
            mass = pp[chunks]
            ratio = p[:, j].mean() / np.maximum(mass.mean(1), 1e-15)
            unexpl = np.mean((p[:, j] - ratio[:, None] * mass) ** 2, 1) / max(
                p[:, j].var(), 1e-15
            )
            info[chunks] -= ranks[j] * (1 - np.minimum(unexpl, 1))
    seenc = {}
    paths = []

    def evaluate(items):
        new = list(
            dict.fromkeys(s for s in items if s not in seenc and coords(s, d) > 0)
        )
        if new:
            pad = np.zeros((len(new), d), dtype=int)
            for i, s in enumerate(new):
                pad[i, : len(s)] = s
            seenc.update(zip(new, measures(pad, values, anchor, noise, info, full)))

    def pick(items, axis):
        return min(items, key=lambda s: (seenc[s][axis], seenc[s][0], s))

    masks = [tuple(b for b in bits if b & i) for i in range(1, mask + 1)]
    pooled = [
        tuple(sorted(s + (mask ^ sum(s),))) if sum(s) != mask else s for s in masks
    ]
    evaluate(masks + pooled)
    if d <= 6:
        evaluate(parts(bits))
    frontier = [bits]
    for depth in range(d - 1, 1, -1):
        poss = set(z for q in frontier for z in expand(q))
        evaluate(poss)
        frontier = list(dict.fromkeys(pick(poss, i) for i in range(4)))
        for i, s in enumerate(frontier):
            paths.append(("beam", s))
    # Distinct sequential paths and local swap improvement, including rejected intermediates.
    for tag, initial in [
        ("backward", bits),
        ("forward", (pick([(b,) for b in bits], 1))),
        ("greedy_merge", bits),
    ]:
        s = initial
        while True:
            paths.append((tag, s))
            if tag == "greedy_merge":
                opts = list(expand(s)) if len(s) > 2 else []
            elif tag == "forward":
                opts = [tuple(sorted(s + (b,))) for b in bits if b not in s]
            else:
                opts = [tuple(b for b in s if b != z) for z in s] if len(s) > 1 else []
            if not opts:
                break
            evaluate(opts)
            s = pick(opts, 0 if tag == "greedy_merge" else 1)
            if tag == "backward" and len(s) < d:
                swap = s
                while True:
                    opts = [
                        tuple(sorted(set(swap) - {a} | {b}))
                        for a in swap
                        for b in bits
                        if b not in swap
                    ] + [swap]
                    new = pick(opts, 1)
                    if new == swap:
                        break
                    swap = new
                paths.append(("swap", swap))
    records = []
    for m in range(1, d):
        ss = [s for s in seenc if coords(s, d) == m]
        if not ss:
            continue
        Z = np.stack([seenc[s] for s in ss])
        r = pd.DataFrame(Z).rank(pct=True, method="min").to_numpy()
        balanced = ss[min(range(len(ss)), key=lambda i: (max(r[i]), sum(r[i]), ss[i]))]
        # Exact 2-D nondominance for this screened universe.
        front = []
        best = np.inf
        for i in sorted(range(len(ss)), key=lambda i: (Z[i, 0], Z[i, 1], ss[i])):
            if Z[i, 1] < best:
                front.append(ss[i])
                best = Z[i, 1]
        seeds = [
            balanced,
            pick(ss, 0),
            pick(ss, 1),
            pick(ss, 2),
            pick(ss, 3),
            front[len(front) // 2],
        ]
        candidates = list(
            dict.fromkeys(seeds + [s for tag, s in paths if coords(s, d) == m])
        )
        for s in candidates:
            q, err, nv, inf = seenc[s]
            records.append(
                dict(
                    s=s,
                    dim=m,
                    loss=q,
                    anchor_error=err,
                    noise=nv,
                    info_loss=inf + ranks.sum(),
                    on_front=s in front,
                    path=",".join(sorted(set(tag for tag, z in paths if z == s))),
                    tested=len(ss),
                    front_n=len(front),
                    short=s in seeds or s == bits,
                )
            )
    return pd.DataFrame(records), fs, seenc
