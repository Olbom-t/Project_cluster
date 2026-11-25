"""Progressive scoring of direct projections and disjoint aggregates."""

from pathlib import Path
import sys
import numpy as np
from numba import njit
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "v9"))
from search import (
    atom,
    coords,
    parts,
    expand,
    project,
    dist,
    fit,
    fit_grid,
    name,
    stage_a,
    v,
    overlap,
    feature_stats,
    sums,
    measures,
)
from itertools import combinations

SETTINGS = dict(panel=256, pairs=3072, beam=6, finalists=4)
WIDE = dict(panel=384, pairs=6144, beam=12, finalists=8)


def historical(d):
    s = {14: (16, 32, 5828, 10507), 4: (2, 8)}.get(d)
    if not s:
        return set()
    if d == 4:
        return {s, (2,), (8,)}
    return {q for q in parts(s) if len(q) > 1}


def panel(n, limit):
    return np.sort(np.random.default_rng(104971).permutation(n)[:limit])


class Proxy:
    def __init__(self, c, pairs, seed=101701):
        p = stage_a.shares(c)
        n, d = p.shape
        rng = np.random.default_rng(seed)
        a = rng.integers(n, size=pairs)
        b = (a + np.random.default_rng(seed + 1).integers(1, n, size=pairs)) % n
        self.delta = p[a] - p[b]
        self.full = np.abs(self.delta).sum(1) * 0.5
        F = dist(p)
        y, md = fit(F, ("medoids", 5))
        near = F[:, md].copy()
        near[np.arange(n), y] = np.inf
        self.rival = p - p[md[near.argmin(1)]]
        self.own = p - p[md[y]]
        self.p = p
        fs = feature_stats(c, ("medoids", 5), y, md, F)
        self.priority = (
            np.max(
                rankdata(
                    np.column_stack(
                        [
                            fs.between,
                            fs.conditional_MSE,
                            fs.ablation_Q95,
                            -fs.ablation_H,
                            -fs.ablation_M,
                        ]
                    ),
                    axis=0,
                ),
                axis=1,
            )
            / d
        )
        self.h = 1 / np.maximum(1, np.rint(0.95 * c.sum(1)))
        self.cov = np.cov(p, rowvar=False, bias=True)
        self.mean = p.mean(0)
        self.diag = np.diag(self.cov)
        self.cache = {}
        self.scores = {}

    def block(self, b):
        if b not in self.cache:
            js = [j for j in range(self.p.shape[1]) if b >> j & 1]
            mass = self.p[:, js].sum(1)
            ratio = self.mean[js] / max(mass.mean(), 1e-15)
            residual = (
                self.diag[js]
                - 2 * ratio * self.cov[np.ix_(js, js)].sum(1)
                + ratio**2 * self.cov[np.ix_(js, js)].sum()
            )
            retained = np.maximum(
                0, 1 - np.maximum(residual, 0) / np.maximum(1e-15, self.diag[js])
            )
            self.cache[b] = (
                np.abs(self.delta[:, js].sum(1)) * 0.5,
                np.abs(self.rival[:, js].sum(1)) - np.abs(self.own[:, js].sum(1)),
                np.mean(mass * (1 - mass) * self.h),
                -self.priority[js] @ retained,
            )
        return self.cache[b]

    def eval(self, states):
        todo = sorted(set(states) - self.scores.keys())
        if not todo:
            return
        blocks = sorted(set(b for s in todo for b in s))
        rows = [self.block(b) for b in blocks]
        idx = {b: i + 1 for i, b in enumerate(blocks)}
        arr = [
            np.ascontiguousarray(np.array([np.zeros_like(a[0]), *a]))
            for a in zip(*rows)
        ]
        for l in range(0, len(todo), 500):
            group = todo[l : l + 500]
            pad = np.zeros((len(group), self.p.shape[1]), dtype=np.int64)
            for i, s in enumerate(group):
                pad[i, : len(s)] = [idx[b] for b in s]
            self.scores.update(zip(group, fast_scores(pad, *arr, self.full)))


@njit(cache=True)
def fast_scores(S, V, A, N, I, F):
    out = np.empty((len(S), 4))
    j = int(np.ceil(0.99 * len(F))) - 1
    for i in range(len(S)):
        loss = F.copy()
        gap = np.zeros(A.shape[1])
        noise = 0.0
        info = 0.0
        for b in S[i]:
            if b == 0:
                break
            loss -= V[b]
            gap += A[b]
            noise += N[b]
            info += I[b]
        out[i, 0] = max(0.0, np.partition(loss, j)[j])
        out[i, 1] = np.mean(gap <= 0)
        out[i, 2] = noise
        out[i, 3] = info
    return out


def diverse(scores, states, k):
    states = sorted(states)
    if len(states) <= k:
        return states
    a = np.array([scores[s] for s in states])
    ranks = rankdata(a, axis=0, method="min")
    orders = [
        np.lexsort((np.arange(len(a)), a[:, 0], ranks.max(1))),
        np.lexsort((np.arange(len(a)), a[:, 3], a[:, 0])),
        np.lexsort((np.arange(len(a)), a[:, 0], a[:, 1])),
        np.lexsort((np.arange(len(a)), a[:, 0], a[:, 3])),
        np.lexsort((np.arange(len(a)), a[:, 0], a[:, 2])),
    ]
    seen = {}
    for indices in zip(*orders):
        for i in indices:
            seen[states[i]] = None
            if len(seen) == k:
                return list(seen)
    return list(seen)


def direct_screen(proxy, bits):
    # Dynamic sums for the entire direct + residual family on the inexpensive pass.
    d = len(bits)
    mask = (1 << d) - 1
    idx = np.array([(b & -b).bit_length() - 1 for b in range(mask + 1)])

    def cache(x):
        return sums(idx, np.ascontiguousarray(x.T))

    direct = cache(np.abs(proxy.delta) * 0.5)
    signed = cache(proxy.delta)
    A = cache(np.abs(proxy.rival) - np.abs(proxy.own))
    rv = cache(proxy.rival)
    ow = cache(proxy.own)
    mass = cache(proxy.p)
    unitnoise = (proxy.p * (1 - proxy.p) * proxy.h[:, None]).mean(0)
    count = np.arange(mask + 1)
    binary = ((count[:, None] & np.array(bits)) > 0).astype(float)
    noise = binary @ unitnoise
    info = -binary @ proxy.priority
    var = (binary @ proxy.cov * binary).sum(1)
    cross = binary @ proxy.cov
    ratios = proxy.mean[None, :] / np.maximum((binary @ proxy.mean)[:, None], 1e-15)
    residual = proxy.diag - 2 * ratios * cross + ratios**2 * var[:, None]
    kept = np.maximum(0, 1 - np.maximum(residual, 0) / np.maximum(proxy.diag, 1e-15))
    groupinfo = -(kept * binary) @ proxy.priority
    groupnoise = np.einsum("ij,j->i", mass * (1 - mass), proxy.h) / len(proxy.p)
    j = int(np.ceil(0.99 * len(proxy.full))) - 1
    for first in range(1, mask + 1, 384):
        b = count[first : first + 384]
        comp = mask ^ b
        columns = [
            np.partition(proxy.full - direct[b], j, axis=1)[:, j],
            (A[b] <= 0).mean(1),
            noise[b],
            info[b],
        ]
        pooled = [
            np.partition(proxy.full - direct[b] - 0.5 * abs(signed[comp]), j, axis=1)[
                :, j
            ],
            (A[b] + abs(rv[comp]) - abs(ow[comp]) <= 0).mean(1),
            noise[b] + groupnoise[comp],
            info[b] + groupinfo[comp],
        ]
        for m, x, z in zip(b, np.array(columns).T, np.array(pooled).T):
            s = tuple(t for t in bits if m & t)
            proxy.scores[s] = x
            if mask ^ int(m):
                proxy.scores[tuple(sorted(s + (mask ^ int(m),)))] = z


def search(c, panel_size=256, pairs=3072, beam=6, finalists=4):
    d = c.shape[1]
    bits = atom(d)
    first = Proxy(c[panel(len(c), min(panel_size, 144))], 192)
    if d <= 6:
        states = {tuple(q) for k in range(1, d + 1) for q in combinations(bits, k)}
        states.update(q for q in parts(bits) if len(q) > 1)
        first.eval(states)
    else:
        direct_screen(first, bits)
        frontier = [bits]
        for level in range(d - 1, 1, -1):
            ext = {z for s in frontier for z in expand(s)}
            first.eval(ext)
            frontier = diverse(first.scores, ext, beam)
    bydim = {m: [] for m in range(1, d)}
    for s in first.scores:
        bydim[coords(s, d)].append(s)
    working = {
        m: diverse(first.scores, g, max(12, 4 * finalists)) for m, g in bydim.items()
    }
    prox = first
    stages = sorted(set([min(pairs, 768), pairs]))
    for total in stages:
        if total == 192 and panel_size <= 144:
            continue
        prox = Proxy(c[panel(len(c), panel_size)], total)
        prox.eval([s for g in working.values() for s in g])
        if total != pairs:
            # Refine all distinct leaders plus candidates close to a leader along
            # either empirical-Q99 or competing-center error; bounded breadth.
            for m, g in working.items():
                leaders = diverse(prox.scores, g, finalists)
                near = [
                    s
                    for s in g
                    if any(
                        abs(prox.scores[s][0] - prox.scores[t][0]) <= 0.01
                        or abs(prox.scores[s][1] - prox.scores[t][1]) <= 0.02
                        for t in leaders
                    )
                ]
                working[m] = list(
                    dict.fromkeys(leaders + diverse(prox.scores, near, 2 * finalists))
                )
    short = set(s for g in working.values() for s in diverse(prox.scores, g, finalists))
    checked = set(first.scores) if d <= 6 else set(short)
    checked.update(historical(d) | {bits})
    return checked, short, len(first.scores)
