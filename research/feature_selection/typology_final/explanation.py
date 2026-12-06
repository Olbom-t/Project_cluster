"""Exact coordinate contributions to a precinct's full-TV assignment margin."""

import numpy as np
import pandas as pd


def decompose(counts, y, names):
    x = counts / counts.sum(1, keepdims=True)
    k = y.max() + 1
    n, d = x.shape
    if k < 2:
        raise ValueError("At least two groups required for a competing assignment")
    sizes = np.bincount(y)
    delta = np.empty((k, n, d))
    for h in range(k):
        values = x[y == h]
        for j in range(d):
            a = np.sort(values[:, j])
            s = np.r_[0, np.cumsum(a)]
            m = np.searchsorted(a, x[:, j])
            v = x[:, j]
            delta[h, :, j] = ((2 * m - len(a)) * v + s[-1] - 2 * s[m]) / (2 * len(a))
    idx = np.arange(n)
    distance = delta.sum(2)
    distance[y, idx] = np.inf
    rival = distance.argmin(0)
    own = delta[y, idx, :] * (sizes[y] / np.maximum(sizes[y] - 1, 1))[:, None]
    contribution = delta[rival, idx, :] - own
    contribution[sizes[y] == 1] = np.nan
    frame = pd.DataFrame(contribution, columns=names)
    frame.insert(0, "rival", rival + 1)
    return frame
