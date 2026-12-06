"""Interpretable binary partitions with full-profile responses and restricted split coordinates."""

from dataclasses import dataclass
import heapq
import numpy as np
from numba import njit

GRID = (3, 5, 8, 12, 20, 32, 50, 80)
LEVELS = (0.10, 0.15, 0.20)


@njit(cache=True)
def best_split(p, bins, indices, features):
    n = len(indices)
    d = p.shape[1]
    total = np.zeros(d)
    for i in indices:
        for j in range(d):
            total[j] += p[i, j]
    best = 0.0
    position = -1
    boundary = 0
    for j in features:
        count = np.zeros(21, np.int64)
        sums = np.zeros((21, d))
        for i in indices:
            b = bins[i, j]
            count[b] += 1
            for h in range(d):
                sums[b, h] += p[i, h]
        left = 0
        acc = np.zeros(d)
        for t in range(1, 20):
            left += count[t - 1]
            for h in range(d):
                acc[h] += sums[t - 1, h]
            if left < 2 or n - left < 2:
                continue
            val = 0.0
            for h in range(d):
                delta = acc[h] / left - (total[h] - acc[h]) / (n - left)
                val += delta * delta
            gain = np.round(left * ((n - left) / n) * val, 12)
            if gain > best:
                best, position, boundary = gain, j, t
    return best, position, boundary


def cut_stats(p, nodes):
    codes, y = np.unique(nodes, return_inverse=True)
    size = np.bincount(y)
    center = np.stack([np.bincount(y, weights=v) / size for v in p.T], axis=1)
    radius = np.abs(p - center[y]).sum(1) / 2
    coverage = []
    for level in LEVELS:
        m = np.bincount(y[radius <= level / 2 + 1e-14], minlength=len(size))
        ok = (20 * m * (m - 1) >= 19 * size * (size - 1)) & (size >= 2)
        coverage.append(size[ok].sum() / len(p))
    return y, codes, coverage, float(np.quantile(radius, 0.95))


@dataclass
class Partition:
    y: np.ndarray
    leaves: np.ndarray
    splits: list
    features: tuple
    coverage: list
    radius: float
    level: int

    @property
    def k(self):
        return len(self.leaves)

    @property
    def active(self):
        return sorted({j for _, j, _, _ in self.splits})

    def predict(self, counts):
        x = np.asarray(counts)
        total = x.sum(1)
        if (total <= 0).any():
            raise ValueError("Positive ballot totals required")
        nodes = np.zeros(len(x), dtype=int)
        for step, (parent, j, t, _) in enumerate(self.splits):
            ix = np.flatnonzero(nodes == parent)
            nodes[ix] = 2 * step + 1 + (20 * x[ix, j] >= t * total[ix]).astype(int)
        return np.searchsorted(self.leaves, nodes)


def grow(p, bins, features, *, fixed_k=None):
    features = np.array(sorted(features), dtype=int)
    nodes = np.zeros(len(p), dtype=int)
    paths = {0: np.arange(len(p))}
    queue = []
    splits = []
    options = []

    def insert(node):
        gain, j, t = best_split(p, bins, paths[node], features)
        if gain > 0:
            heapq.heappush(queue, (-gain, node, j, t))

    insert(0)
    while True:
        k = len(paths)
        if k in GRID or k == fixed_k or not queue:
            y, codes, cov, r = cut_stats(p, nodes)
            level = next((v for v, a in enumerate(cov) if a >= 0.9), 3)
            priority = (level, k) if level < 3 else (level, -cov[-1], r, k)
            options.append(
                (
                    priority,
                    Partition(y, codes, list(splits), tuple(features), cov, r, level),
                )
            )
        if k == fixed_k or k == GRID[-1] or not queue:
            break
        neg, parent, j, t = heapq.heappop(queue)
        ix = paths.pop(parent)
        right = bins[ix, j] >= t
        for offset, mask in enumerate((~right, right), 1):
            node = len(splits) * 2 + offset
            paths[node] = ix[mask]
            nodes[paths[node]] = node
            insert(node)
        splits.append((parent, j, t, -neg))
    return (
        options[-1][1]
        if fixed_k is not None
        else min(options, key=lambda item: item[0])[1]
    )


def branches(counts, *, fixed_k=None):
    x = np.asarray(counts)
    if (
        x.ndim != 2
        or x.shape[1] not in (4, 14)
        or not np.issubdtype(x.dtype, np.integer)
        or (x < 0).any()
        or (x.sum(1) <= 0).any()
    ):
        raise ValueError(
            "Four or fourteen nonnegative integer vote counts with positive row totals required"
        )
    x = x.astype(np.int64)
    total = x.sum(1, keepdims=True)
    p = x / total
    bins = 20 * x // total
    d = x.shape[1]
    full = grow(p, bins, range(d), fixed_k=fixed_k)
    models = {"tree_full": full}
    if d == 14:
        importance = np.zeros(d)
        for _, j, _, gain in full.splits:
            importance[j] += gain
        cache = {}
        for arm, score in [
            ("informed", importance),
            ("mass", p.mean(0)),
            ("variance", p.var(0)),
        ]:
            subset = tuple(sorted(np.argsort(-score, kind="stable")[:6]))
            if subset not in cache:
                cache[subset] = grow(p, bins, subset, fixed_k=fixed_k)
            models[arm] = cache[subset]
        reduced = models["informed"]
        eps = min(0.01, 0.1 * max(full.radius, 0.05))
        choose = (
            reduced.level <= full.level
            and reduced.k <= full.k
            and reduced.coverage[0] >= full.coverage[0] - 0.02 - 1e-12
            and reduced.radius <= full.radius + eps + 1e-12
        )
        models["joint"] = reduced if choose else full
    else:
        models["joint"] = full
    return models
