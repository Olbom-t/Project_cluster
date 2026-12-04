"""Deterministic bisecting initialization and unweighted k-medians refinement."""

import numpy as np
from scipy.spatial.distance import cdist


def partition(x, k):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not (1 <= k <= len(x)) or not np.isfinite(x).all():
        raise ValueError("Invalid feature matrix or group count")

    def node(indices):
        points = x[indices]
        dispersion = np.abs(points - np.median(points, axis=0)).sum(axis=0)
        return indices, dispersion

    nodes = [node(np.arange(len(x)))]
    for _ in range(1, k):
        h = max(
            (j for j in range(len(nodes)) if len(nodes[j][0]) > 1),
            key=lambda j: nodes[j][1].sum(),
        )
        ix, dispersion = nodes[h]
        ordered = ix[np.argsort(x[ix, dispersion.argmax()], kind="stable")]
        middle = len(ix) // 2
        nodes[h] = node(ordered[:middle])
        nodes.append(node(ordered[middle:]))
    labels = np.empty(len(x), dtype=int)
    for h, (ix, _) in enumerate(nodes):
        labels[ix] = h
    rows = np.arange(len(x))
    for step in range(1, 101):
        centers = np.array([np.median(x[labels == j], axis=0) for j in range(k)])
        distances = cdist(x, centers, metric="cityblock")
        nearest = distances.argmin(axis=1)
        keep = distances[rows, labels] <= distances[rows, nearest]
        nearest[keep] = labels[keep]
        sizes = np.bincount(nearest, minlength=k)
        for empty in np.flatnonzero(sizes == 0):
            costs = np.where(sizes[nearest] > 1, distances[rows, nearest], -np.inf)
            i = int(costs.argmax())
            sizes[nearest[i]] -= 1
            nearest[i] = empty
            sizes[empty] = 1
        if np.array_equal(nearest, labels):
            return labels, step, True
        labels = nearest
    return labels, step, False


def anchored_partition(x, F, start, margin):
    """Keep well-separated original members and a medoid of every group."""
    labels = np.asarray(start, dtype=int).copy()
    locked = margin > 0.02 + 1e-12
    k = len(np.unique(labels))
    if not np.array_equal(np.unique(labels), np.arange(k)):
        raise ValueError("Expected contiguous nonempty groups")
    for h in range(k):
        ix = np.flatnonzero(labels == h)
        representative = ix[np.argmin(F[np.ix_(ix, ix)].sum(axis=1))]
        locked[representative] = True
    rows = np.arange(len(labels))
    for step in range(1, 101):
        centers = np.array([np.median(x[labels == j], axis=0) for j in range(k)])
        distances = cdist(x, centers, metric="cityblock")
        nearest = distances.argmin(axis=1)
        keep = locked | (distances[rows, labels] <= distances[rows, nearest])
        nearest[keep] = labels[keep]
        if np.array_equal(nearest, labels):
            return labels, step, True
        labels = nearest
    return labels, step, False
