"""Original a18 rankings, CM margins and Cluster_sufficiency local damage."""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from numba import njit
CRITERIA = {'q': 1, 'c10': -1, 'sil': -1, 'unjustified': 1, 'loss': 1, 'stability': -1}
def rank_points(frame, criteria):
    out = frame.copy().reset_index(drop=True)
    ranks = []
    for col, direction in criteria.items():
        rank = rankdata(
            np.round(out[col].to_numpy(dtype=float) * direction, 12), method="min"
        ).astype(int)
        ranks.append(rank)
    vectors = np.stack(ranks, axis=1)
    out["rank_vector"] = ["/".join(map(str, sorted(v, reverse=True))) for v in vectors]
    keys = [
        (
            tuple(sorted(v, reverse=True)),
            tuple(map(int, m.split("."))) if m != "FULL" else (),
        )
        for v, m in zip(vectors, out["mask"])
    ]
    best = min(range(len(out)), key=keys.__getitem__)
    out["winner"] = np.arange(len(out)) == best
    return out

def select(df):
    curves = pd.concat(
        [rank_points(g, CRITERIA) for _, g in df.groupby("dim")], ignore_index=True
    )
    budgets = curves[curves.winner]
    decision = rank_points(budgets, {**CRITERIA, "dim": 1})
    return curves, decision

@njit(cache=True)
def margins(D, y):
    k = y.max() + 1
    sizes = np.bincount(y, minlength=k)
    out = np.full(len(y), -np.inf)
    for i in range(len(y)):
        g = y[i]
        if sizes[g] < 2:
            continue
        sums = np.zeros(k)
        for j in range(len(y)):
            sums[y[j]] += D[i, j]
        nearest = np.inf
        for h in range(k):
            if h != g and sizes[h]:
                nearest = min(nearest, sums[h] / sizes[h])
        if np.isfinite(nearest):
            out[i] = nearest - sums[g] / (sizes[g] - 1)
    return out

@njit(cache=True)
def local(F, y, idx, fold, drop):
    n = len(y)
    k = y.max() + 1
    sizes = np.bincount(y, minlength=k)
    L = np.zeros((len(idx), 3))
    for pos in range(len(idx)):
        i = idx[pos]
        g = y[i]
        counts = np.zeros(k)
        sums = np.zeros(k)
        own = np.empty(int(sizes[g]))
        near = np.inf
        for j in range(n):
            if i == j or fold[j] == drop:
                continue
            val = F[i, j]
            near = min(val, near)
            h = y[j]
            if g == h:
                own[int(counts[h])] = val
            counts[h] += 1
            sums[h] += val
        if sizes[g] == 1:
            L[pos, 2] = max(0.0, 0.10 - near)
        elif counts[g] == 0:
            L[pos, :] = np.nan
        else:
            other = np.inf
            for h in range(k):
                if h != g and counts[h] > 0:
                    other = min(other, sums[h] / counts[h])
            if not np.isfinite(other):
                L[pos, :] = np.nan
            else:
                L[pos, 0] = np.quantile(own[: int(counts[g])], 0.90) - near
                L[pos, 1] = max(0.0, sums[g] / counts[g] - other)
    return L

def budgets(d):
    return (
        [1, 2]
        if d == 4
        else sorted({r for r in (3, 6, 9, 12) if r < d - 1}) or list(range(1, d - 1))
    )
