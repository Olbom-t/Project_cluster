"""One fixed-k refinement from repeatable pairs and bounded full-TV cores."""

import numpy as np
from numba import njit


@njit(cache=True)
def ball(F, ix):
    best = 0
    density = 0
    mean = np.inf
    for i in ix:
        cnt = 0
        total = 0.0
        for j in ix:
            if F[i, j] <= 0.05 + 1e-12:
                cnt += 1
                total += F[i, j]
        avg = total / cnt
        if cnt > density or (
            cnt == density and (avg < mean or (avg == mean and i < best))
        ):
            best = i
            density = cnt
            mean = avg
    return best, density, mean


@njit(cache=True)
def distances(F, z, k):
    sizes = np.bincount(z, minlength=k)
    sums = np.zeros((len(z), k))
    for i in range(len(z)):
        for j in range(len(z)):
            sums[i, z[j]] += F[i, j]
    return sums, sizes


@njit(cache=True)
def transfer(F, y, support, core_dist, locks, stable, bound):
    k = len(bound)
    z = y.copy()
    sums, sizes = distances(F, z, k)
    target = np.full(len(y), -1)
    gain = np.zeros(len(y))
    for i in range(len(y)):
        g = y[i]
        if locks[i] or sizes[g] < 2:
            continue
        for h in range(k):
            if h == g or not stable[h] or support[i, h] < support[i, g]:
                continue
            if core_dist[i, h] >= core_dist[i, g] - 1e-12:
                continue
            if sums[i, h] / sizes[h] >= sums[i, g] / (sizes[g] - 1) - 1e-12:
                continue
            prev = target[i]
            if (
                prev < 0
                or core_dist[i, h] < core_dist[i, prev]
                or (
                    core_dist[i, h] == core_dist[i, prev]
                    and support[i, h] > support[i, prev]
                )
            ):
                target[i] = h
        if target[i] >= 0:
            gain[i] = core_dist[i, g] - core_dist[i, target[i]]
    for i in np.argsort(-gain, kind="mergesort"):
        h = target[i]
        g = z[i]
        if h < 0 or sizes[g] < 2:
            continue
        if sums[i, h] / sizes[h] >= sums[i, g] / (sizes[g] - 1) - 1e-12:
            continue
        admissible = True
        for j in range(len(y)):
            if z[j] == h and F[i, j] > bound[h] + 1e-12:
                admissible = False
                break
        if admissible:
            z[i] = h
            sizes[h] += 1
            sizes[g] -= 1
            for j in range(len(y)):
                sums[j, h] += F[i, j]
                sums[j, g] -= F[i, j]
    return z, target


def refine(F, y, members):
    y = np.asarray(y, dtype=np.int64)
    k = int(y.max() + 1)
    if members.shape != (8, len(y)) or not np.array_equal(np.unique(y), np.arange(k)):
        raise ValueError("Contiguous group IDs and eight aligned partitions required")
    _, inverse = np.unique(np.column_stack((y, members.T)), axis=0, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    blocks = np.split(order, np.flatnonzero(np.diff(inverse[order])) + 1)
    candidates = {}
    for ix in blocks:
        if len(ix) < 2:
            continue
        i, n, avg = ball(F, ix)
        g = y[i]
        if n < 2:
            continue
        key = (-n, avg, i)
        if g not in candidates or key < candidates[g][0]:
            candidates[g] = (key, ix[F[i, ix] <= 0.05 + 1e-12])
    core_dist = np.empty((len(y), k))
    support = np.empty((len(y), k), dtype=np.int8)
    locks = np.zeros(len(y), dtype=bool)
    verified = locks.copy()
    stable = np.zeros(k, dtype=bool)
    limit = np.empty(k)
    representatives = []
    size = []
    for g in range(k):
        a = np.flatnonzero(y == g)
        D = F[np.ix_(a, a)]
        limit[g] = (
            max(0.10, np.quantile(D[np.triu_indices(len(a), 1)], 0.95))
            if len(a) > 1
            else 0.10
        )
        if g in candidates:
            (_, _, rep), core = candidates[g]
            stable[g] = True
            verified[core] = True
        else:
            rep = a[D.sum(1).argmin()]
            core = np.array([rep])
        locks[core] = True
        representatives.append(rep)
        size.append(len(core))
        core_dist[:, g] = F[:, core].mean(1)
        same = members == members[:, rep, None]
        support[:, g] = np.minimum(same[:4].sum(0), same[4:].sum(0))
    z, target = transfer(F, y, support, core_dist, locks, stable, limit)
    assert np.array_equal(z[locks], y[locks]) and len(np.unique(z)) == k
    return z, dict(
        verified=verified,
        locks=locks,
        stable=stable,
        limit=limit,
        representatives=np.array(representatives),
        size=np.array(size),
        proposals=target,
        support=support[np.arange(len(y)), z] / 4,
    )
