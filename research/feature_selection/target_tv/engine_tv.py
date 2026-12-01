"""Budgeted optimization on disjoint cuts of a full-profile partition tree."""

import numpy as np
from numba import njit
from scipy.stats import t
from functools import lru_cache

GRID = (2, 3, 4, 5, 6, 8, 12, 20, 32, 50, 80)
LEVELS = np.array([0.05, 0.10, 0.15, 0.20])


@lru_cache(None)
def crit(k):
    return t.ppf(1 - 0.05 / k, 7)


def group(D, ix, fold):
    a, b = np.triu_indices(len(ix), 1)
    v = D[ix[a], ix[b]]
    v_sort = np.sort(v)
    q = np.quantile(v_sort, 0.95)
    ff = fold[ix]
    jq = [
        np.quantile(w, 0.95) if len(w) else np.nan
        for j in range(8)
        for w in [v[(ff[a] != j) & (ff[b] != j)]]
    ]
    return v_sort, q, np.sqrt(7) * np.std(jq)


@njit(cache=True)
def optimize(children, values, K):
    scores = np.full((len(values), K + 1), -np.inf)
    splits = np.zeros(scores.shape, np.int32)
    for v in range(len(values) - 1, -1, -1):
        scores[v, 1] = values[v]
        a, b = children[v]
        if a < 0:
            continue
        for k in range(2, K + 1):
            for j in range(1, k):
                gain = scores[a, j] + scores[b, k - j]
                if gain > scores[v, k]:
                    scores[v, k] = gain
                    splits[v, k] = j
    return scores[0, K], splits


def recover(children, splits, k, v=0):
    if k == 1:
        return [v]
    j = splits[v, k]
    a, b = children[v]
    return recover(children, splits, j, a) + recover(children, splits, k - j, b)


class Tree:
    def __init__(self, p, D):
        self.n = n = len(p)
        self.D = D
        self.fold = fold = np.random.default_rng(97831).permutation(n) % 8
        self.ix = []
        self.values = []
        qs = []
        ss = []
        children = []

        def build(ix):
            v = len(self.ix)
            self.ix.append(ix)
            children.append((-1, -1))
            vals, q, se = group(D, ix, fold) if v else (np.empty(0), 1.0, 0.0)
            self.values.append(vals)
            qs.append(q)
            ss.append(se)
            if len(ix) >= 24:
                x = p[ix]
                lo, hi = np.quantile(x, [0.1, 0.9], axis=0)
                axis = np.lexsort(
                    (np.arange(x.shape[1]), -np.ptp(x, axis=0), -(hi - lo))
                )[0]
                sort = ix[np.lexsort((ix, x[:, axis]))]
                half = len(ix) // 2
                children[v] = build(sort[:half]), build(sort[half:])
            return v

        build(np.arange(n))
        self.children = np.array(children)
        self.q = np.array(qs)
        self.se = np.array(ss)
        self.sizes = np.array([len(g) for g in self.ix])
        self.capacity = int((self.children[:, 0] < 0).sum())
        self.pairs = self.sizes * (self.sizes - 1) // 2
        self.sums = np.array([x.sum() for x in self.values])
        self.hist = np.stack(
            [
                np.searchsorted(x, np.arange(201) * 0.005, side="right")
                for x in self.values
            ]
        )
        self.total = D.sum() / 2

    def covered(self, k, levs):
        # Place values encode lexicographic integer counts; final tie penalty is <1.
        score = np.zeros(len(self.q))
        upper = self.q + crit(k) * self.se
        for level in levs:
            score = score * (self.n + 1) + self.sizes * (upper <= level + 1e-12)
        return score - self.sums / (self.total + 1)

    def cut(self, k, arm):
        if arm == "Q":
            lo = -1
            hi = 200
            while hi - lo > 1:
                mid = (lo + hi) // 2
                obj = 20 * self.hist[:, mid] - 19 * self.pairs
                value, _ = optimize(self.children, obj, k)
                if value >= 0:
                    hi = mid
                else:
                    lo = mid
            val = 20 * self.hist[:, hi] - 19 * self.pairs
        else:
            levs = (0.1, 0.15, 0.2) if arm == "C" else (float(arm) / 100,)
            val = self.covered(k, levs)
        _, sp = optimize(self.children, val, k)
        vs = recover(self.children, sp, k)
        y = np.empty(self.n, np.int32)
        for h, node in enumerate(vs):
            y[self.ix[node]] = h
        return y, vs

    def metrics(self, vs):
        k = len(vs)
        ix = np.array(vs)
        sizes = self.sizes[ix]
        q = self.q[ix]
        upper = q + crit(k) * self.se[ix]
        pooled = np.concatenate([self.values[v] for v in vs])
        median, q90, q95 = np.quantile(pooled, [0.5, 0.9, 0.95])
        tot = self.sums[ix].sum()
        gap = (self.total - tot) / (
            self.n * (self.n - 1) / 2 - len(pooled)
        ) - tot / len(pooled)
        return dict(
            k=k,
            median=median,
            q90=q90,
            q=q95,
            big=sizes.max(),
            bigq=q[np.argmax(sizes)],
            worst=q.max(),
            minimum=sizes.min(),
            gap=gap,
            **{
                "c" + str(round(100 * t)): sizes[upper <= t + 1e-12].sum() / self.n
                for t in LEVELS
            },
        )


def select(rows):
    picks = {}
    for arm in ("C", "Q"):
        candidates = [v for v in rows if v["arm"] == arm]
        pool = [v for v in candidates if v["gap"] > 0] or candidates
        if arm == "C":
            good = [v for v in pool if v["c10"] >= 0.90 - 1e-12]
            if not good:
                good = [
                    v
                    for v in pool
                    if v["c10"] >= max(z["c10"] for z in pool) - 0.02 - 1e-12
                ]
                good = [
                    v
                    for v in good
                    if v["c15"] >= max(z["c15"] for z in good) - 0.02 - 1e-12
                ]
        else:
            good = [v for v in pool if v["q"] <= 0.10 + 1e-12] or [
                v for v in pool if v["q"] <= min(z["q"] for z in pool) + 0.01 + 1e-12
            ]
        picks[arm] = min(good, key=lambda v: v["k"])
    c, q = picks["C"], picks["Q"]
    picks["joint"] = (
        q
        if q["c10"] >= c["c10"] - 0.02 and q["q"] <= c["q"] - 0.01 and q["k"] <= c["k"]
        else c
    )
    return picks


def bound(D, tau, K, minsize=12):
    # Close-pair count necessary for the interpolated Q95 (round down rank).
    n = len(D)
    deg = np.sort(np.sum(D <= tau + 1e-12, axis=1) - 1)[::-1]
    m = np.arange(minsize, n + 1)
    p = m * (m - 1) // 2
    required = (95 * (p - 1)) // 100 + 1
    top = np.cumsum(deg)
    sat = np.minimum(m, np.searchsorted(-deg, 1 - m, side="right"))
    degree_sum = (
        top[m - 1] - np.where(sat > 0, top[np.maximum(sat - 1, 0)], 0) + sat * (m - 1)
    )
    valid = m[degree_sum >= 2 * required]
    maximum = int(valid.max()) if len(valid) else 0
    # Edge budget across disjoint groups. Convex pair counts are least at balanced sizes.
    edges = int(deg.sum() // 2)
    s = np.arange(n + 1)
    g = np.maximum(1, np.minimum(K, s // minsize))
    a, r = np.divmod(s, g)
    pairs = g * a * (a - 1) // 2 + r * a
    good = 95 * (pairs - g) // 100 + 1 <= edges
    return min(n, maximum * K, int(s[good].max())) / n
