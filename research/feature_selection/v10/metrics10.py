import numpy as np
from numba import njit
from scipy.stats import t
from search10 import dist, project

LEVELS = np.array([0.05, 0.10, 0.15, 0.20])
KS = (3, 5, 8, 12, 20, 32, 50, 80)
CRIT = {k: t.ppf(1 - 0.05 / k, 7) for k in KS}


def ordered(p):
    F = dist(p)
    i, j = np.triu_indices(len(p), 1)
    order = np.argsort(F[i, j], kind="stable")
    return (
        F[i[order], j[order]],
        i[order],
        j[order],
        np.random.default_rng(97831).permutation(len(p)) % 8,
    )


@njit(cache=True)
def stats(values, u, w, fold, y, k, critical, uncertainty=False):
    n = len(y)
    sizes = np.bincount(y, minlength=k)
    capacity = int(np.sum(sizes * (sizes - 1) // 2))
    gv = np.empty(capacity)
    gm = np.empty(capacity, np.uint16)
    offsets = np.zeros(k + 1, np.int64)
    offsets[1:] = np.cumsum(sizes * (sizes - 1) // 2)
    pos = offsets[:-1].copy()
    pooled = np.empty(capacity)
    pm = np.empty(capacity if uncertainty else 0, np.uint16)
    total = 0
    for l in range(len(values)):
        g = y[u[l]]
        if g != y[w[l]]:
            continue
        j = pos[g]
        pos[g] += 1
        gv[j] = values[l]
        gm[j] = (1 << fold[u[l]]) | (1 << fold[w[l]])
        pooled[total] = values[l]
        if uncertainty:
            pm[total] = gm[j]
        total += 1
    group = np.zeros((k, 3))
    cov = np.zeros(4)
    for g in range(k):
        sl = gv[offsets[g] : offsets[g + 1]]
        ms = gm[offsets[g] : offsets[g + 1]]
        group[g, 0] = sizes[g]
        group[g, 1:] = np.nan
        if not len(sl):
            continue
        group[g, 1] = quant_sorted(sl, 0.95)
        cuts = np.empty(8)
        for b in range(8):
            z = sl[(ms & (1 << b)) == 0]
            cuts[b] = quant_sorted(z, 0.95) if len(z) else np.nan
        if np.all(np.isfinite(cuts)):
            upper = min(1.0, group[g, 1] + critical * np.sqrt(7.0) * cuts.std())
            group[g, 2] = upper
            for l in range(4):
                cov[l] += (upper <= LEVELS[l] + 1e-12) * sizes[g] / n
    jq = np.zeros(8)
    if uncertainty:
        for b in range(8):
            z = pooled[(pm & (1 << b)) == 0]
            jq[b] = quant_sorted(z, 0.95) if len(z) else np.nan
    return np.array([quant_sorted(pooled, t) for t in (0.5, 0.9, 0.95)]), cov, group, jq


@njit(cache=True)
def quant_sorted(z, q):
    i = q * (len(z) - 1)
    a = int(i)
    return z[a] + (z[min(a + 1, len(z) - 1)] - z[a]) * (i - a)


def geometry(o, y, k, uncertainty=False):
    q, cov, g, jq = stats(*o, y, k, CRIT[k], uncertainty)
    big = np.argmax(g[:, 0])
    return dict(
        median=q[0],
        q90=q[1],
        q=q[2],
        **{"c" + str(t): v for t, v in zip((5, 10, 15, 20), cov)},
        big=int(g[big, 0]),
        bigq=g[big, 1],
        bigupper=g[big, 2],
        worst=np.nanmax(g[:, 1]),
        groups=g,
        jq=jq,
    )


def deformation(p, s, allpairs=False):
    i, j = np.triu_indices(len(p), 1) if allpairs or len(p) <= 450 else sampled(len(p))
    x = project(p, s)
    chunks = []
    for a in range(0, len(i), 50000):
        u, w = i[a : a + 50000], j[a : a + 50000]
        chunks.append((np.abs(p[u] - p[w]).sum(1) - np.abs(x[u] - x[w]).sum(1)) * 0.5)
    return max(0.0, np.quantile(np.concatenate(chunks), 0.99))


def sampled(n):
    rng = np.random.default_rng(79991)
    i = rng.integers(n, size=32768)
    return i, (i + rng.integers(1, n, size=len(i))) % n


@njit(cache=True)
def projected_loss(values, u, w, x):
    losses = np.empty(len(values))
    for i in range(len(values)):
        val = 0.0
        for j in range(x.shape[1]):
            val += abs(x[u[i], j] - x[w[i], j])
        losses[i] = values[i] - 0.5 * val
    return max(0.0, np.quantile(losses, 0.99))
