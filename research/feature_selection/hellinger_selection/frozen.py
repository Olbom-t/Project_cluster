"""Numerical routines preserved from Project_cluster. Sources in README.md."""
from functools import lru_cache
from math import isqrt
import numpy as np
from numba import njit
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from scipy.stats import t

KS = [3, 5, 8, 12, 20, 32, 50, 80]
MODELS = ("hyper", "multi")
PROTOCOL = {"equal_draw_fraction": 0.95}


# v7/resolution.py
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


# v11/distances.py
def validate(c):
    c = np.asarray(c)
    if (
        c.ndim != 2
        or not 2 <= c.shape[1] <= 14
        or not 60 <= len(c) <= 5000
        or not np.issubdtype(c.dtype, np.integer)
        or np.any(c < 0)
    ):
        raise ValueError(
            "Expected 60–5000 precincts and 2–14 nonnegative integral vote columns"
        )
    bound = isqrt(np.iinfo(np.int64).max // 2)
    if (
        np.max(c) > bound
        or np.max(c.astype(np.int64).sum(1)) > bound
        or np.min(c.sum(1)) == 0
    ):
        raise ValueError(
            "Positive row totals up to safe exact integer-TV bound required"
        )
    return c.astype(np.int64, copy=False)

def counts(c, s):
    return np.column_stack(
        [c[:, [j for j in range(c.shape[1]) if b >> j & 1]].sum(1) for b in s]
    )

@njit(cache=True)
def matrix(x, n):
    N = len(n)
    out = np.zeros((N, N))
    for i in range(1, N):
        for j in range(i):
            num = 0
            for a in range(x.shape[1]):
                num += abs(x[i, a] * n[j] - x[j, a] * n[i])
            out[i, j] = num / (2 * n[i] * n[j])
            out[j, i] = out[i, j]
    return out

def exact_matrix(c, s):
    return matrix(counts(c, s), c.sum(1))

def canonical(c, ids=None):
    c = validate(c)
    if ids is not None and (len(ids) != c.shape[1] or len(set(ids)) != len(ids)):
        raise ValueError("Feature identifiers must be unique")
    order = sorted(
        range(c.shape[1]),
        key=lambda j: (
            c[:, j].astype(">i8").tobytes(),
            str(ids[j]) if ids is not None else "",
        ),
    )
    return np.ascontiguousarray(c[:, order]), order


# v9/search.py
def atom(d):
    return tuple(1 << j for j in range(d))


# v6/model.py
def draw(c, seed, model):
    rng = np.random.default_rng(seed)
    n = c.sum(1)
    h = np.maximum(1, np.rint(PROTOCOL["equal_draw_fraction"] * n).astype(int))
    if model not in MODELS:
        raise ValueError(f"Unknown perturbation model: {model}")
    if model == "hyper":
        return np.stack(
            [rng.multivariate_hypergeometric(x, int(m)) for x, m in zip(c, h)]
        )
    return np.stack([rng.multinomial(int(m), x / t) for x, t, m in zip(c, n, h)])


# dimensional_selection/fast_tv.py
@lru_cache(None)
def critical(k):
    return t.ppf(1 - 0.05 / k, 7) * np.sqrt(7)

@njit(cache=True)
def distances(F, ix, fold):
    values = np.empty(len(ix) * (len(ix) - 1) // 2)
    bits = np.empty(len(values), np.uint8)
    q = 0
    for u in range(len(ix)):
        for v in range(u):
            a = ix[u]
            b = ix[v]
            values[q] = F[a, b]
            bits[q] = (1 << fold[a]) | (1 << fold[b])
            q += 1
    return values, bits

def compact_geometry(F, z):
    sizes = np.bincount(z)
    n = len(z)
    k = len(sizes)
    fold = np.random.default_rng(97831).permutation(n) % 8
    groups = np.full(k, np.nan)
    cover = 0
    pooled = []
    for h, size in enumerate(sizes):
        if size < 2:
            continue
        v, b = distances(F, np.flatnonzero(z == h), fold)
        pooled.append(v)
        q = np.quantile(v, 0.95)
        groups[h] = q
        if q <= 0.10 + 1e-12:
            cuts = []
            for j in range(8):
                x = v[(b & (1 << j)) == 0]
                if not x.size:
                    break
                cuts.append(np.quantile(x, 0.95))
            if len(cuts) == 8 and q + critical(k) * np.std(cuts) <= 0.10 + 1e-12:
                cover += size
    return dict(
        q=np.quantile(np.concatenate(pooled), 0.95),
        c10=cover / n,
        bigq=groups[sizes.argmax()],
        worst=np.nanmax(groups),
    )


# dimensional_selection/dimension_fit.py
@njit(cache=True)
def local_scores(F, z):
    k = z.max() + 1
    sizes = np.bincount(z, minlength=k)
    sil = 0.0
    bad = 0
    for i in range(len(z)):
        h = z[i]
        if sizes[h] == 1:
            bad += 1
            continue
        sums = np.zeros(k)
        for j in range(len(z)):
            sums[z[j]] += F[i, j]
        a = sums[h] / (sizes[h] - 1)
        b = np.inf
        for g in range(k):
            if g != h:
                b = min(b, sums[g] / sizes[g])
        if max(a, b) > 0:
            sil += (b - a) / max(a, b)
        if b - a <= 0:
            bad += 1
    return sil / len(z), bad / len(z)


# typology_final/study.py
def quality(F, y):
    if len(np.unique(y)) < 2:
        raise ValueError("The array does not support two distinguishable groups")
    stats = compact_geometry(F, y)
    stats["sil"], stats["unjustified"] = local_scores(F, y)
    return stats


# profile_cover/evaluate.py
def measure(F,y):
    return quality(F,y) if y.max() else dict(**compact_geometry(F,y),sil=np.nan,unjustified=np.nan)


# v12/structure12.py
def chance(y, z, seed):
    # Permute the second partition, including its group sizes. Average over shuffled peers.
    ari, peer, grp = overlap(y, z)
    rng = np.random.default_rng(seed)
    nullp = 0.0
    nullg = 0.0
    for _ in range(32):
        _, p, g = overlap(y, rng.permutation(z))
        nullp += np.nan_to_num(p) / 32
        nullg += g / 32

    def adj(x, n):
        return (np.nan_to_num(x) - n) / np.maximum(1 - n, 1e-12)

    return ari, adj(peer, nullp), adj(grp, nullg)


# stable_links/ensemble.py
def data_draw(x, names, seed, model):
    c, o = canonical(x, names)
    return draw(c, seed, model)[:, np.argsort(o)]
