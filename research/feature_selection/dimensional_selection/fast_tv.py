"""Equivalent full-TV Q95 and C10, avoiding unused quantiles during perturbations."""

import numpy as np
from numba import njit
from scipy.stats import t
from functools import lru_cache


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
