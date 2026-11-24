import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from diptest import diptest
from method import v, dist, fit, stage_a


def modality(c):
    tr, te = v.panels(len(c))
    p = stage_a.shares(c)
    _, _, vt = np.linalg.svd(p[tr] - p[tr].mean(0), full_matrices=False)
    scores = np.ascontiguousarray(p[te] @ vt[0])
    if np.ptp(scores) < 1e-12:
        return 0.0, 1.0
    stat, pvalue = diptest(scores)
    return float(stat), float(pvalue)


def features(c, names, ident):
    p = stage_a.shares(c)
    tr, te = v.panels(len(c))
    out = []
    for j, name in enumerate(names):
        others = np.delete(p, j, axis=1)
        s = others.sum(1, keepdims=True)
        x = np.divide(
            others, s, out=np.full_like(others, 1 / others.shape[1]), where=s > 0
        )
        y, md = fit(dist(x[tr]), ident)
        z = cdist(x[te], x[tr][md], "cityblock").argmin(1)
        means = np.bincount(y, weights=p[tr, j]) / np.bincount(y)
        var = ((p[te, j] - p[tr, j].mean()) ** 2).sum()
        n = c.sum(1)
        h = np.maximum(1, np.rint(0.95 * n))
        vm = p[:, j] * (1 - p[:, j]) / h
        out.append(
            dict(
                name=name,
                mean=p[:, j].mean(),
                zeros=(p[:, j] == 0).mean(),
                variance=p[:, j].var(),
                type_R2=1 - ((means[z] - p[te, j]) ** 2).sum() / var
                if var > 0
                else np.nan,
                noise_M=vm.mean(),
                noise_H=(vm * (n - h) / np.maximum(n - 1, 1)).mean(),
            )
        )
    return pd.DataFrame(out)
