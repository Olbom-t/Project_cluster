"""Full-profile fuzzy TV medoids. The control partition is never an input."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

AREA = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AREA / "typology_final"))
from study import old, quality

GRID = (2, 3, 5, 8, 12, 20, 32, 50)


@dataclass
class Fit:
    membership: np.ndarray
    medoids: np.ndarray
    labels: np.ndarray
    metrics: dict
    scales: list
    rule: str


def prototype_pool(full_tv):
    available = np.ones(len(full_tv), dtype=bool)
    rows = []
    for i in np.random.default_rng(620812).permutation(len(full_tv)):
        if available[i]:
            rows.append(i)
            available[full_tv[i] == 0] = False
            if len(rows) == 256:
                break
    return np.array(sorted(rows))


def build_starts(squared, max_k):
    nearest = np.full(len(squared), np.inf)
    selected = []
    for _ in range(max_k):
        costs = np.minimum(squared, nearest[:, None]).sum(axis=0)
        costs[selected] = np.inf
        index = int(costs.argmin())
        selected.append(index)
        nearest = np.minimum(nearest, squared[:, index])
    return np.array(selected)


def memberships(squared, centers):
    cost = squared[:, centers]
    zero = cost == 0
    smallest = cost.min(axis=1, keepdims=True)
    # Scaling by the row minimum avoids overflow in the reciprocal.
    weights = np.divide(smallest, cost, out=np.zeros_like(cost), where=~zero)
    weights[zero] = 1
    u = weights / weights.sum(axis=1, keepdims=True)
    loss = float(np.sum(u*u*cost))
    return u, loss


def solve_scale(squared, centers):
    u, loss = memberships(squared, centers)
    for step in range(1, 31):
        costs = (u*u).T @ squared
        _, proposed = linear_sum_assignment(costs)
        new_u, new_loss = memberships(squared, proposed)
        if loss - new_loss <= 1e-10 * loss:
            return centers, u, loss, step, True
        centers, u, loss = proposed, new_u, new_loss
    return centers, u, loss, 30, False


def choose(scales):
    pool = [s for s in scales if s['sil'] > 0] or scales
    good = [s for s in pool if s['c10'] >= .9-1e-12 and s['bigq'] <= .1+1e-12]
    if good:
        return min(good, key=lambda s:s['k']), 'C10'
    for level in (.10, .15, .20):
        good = [s for s in pool if max(s['q'],s['worst']) <= level+1e-12]
        if good:
            return min(good,key=lambda s:(s['XB'],s['k'])), f'Q95≤{level:g}'
    return min(pool,key=lambda s:(s['XB'],s['k'])), 'XB'


def fit_tv(full_tv):
    pool = prototype_pool(full_tv)
    n = len(full_tv)
    if len(pool) == 1:
        row = dict(k=1,q=0.,worst=0.,bigq=0.,sil=np.nan,c10=1.,unjustified=np.nan,
                   XB=np.nan,loss=0.,steps=0,converged=True)
        return Fit(np.ones((n,1)),pool,np.zeros(n,dtype=int),row,[row],'one distinct profile')
    squared = np.ascontiguousarray(full_tv[:,pool]**2)
    ks = [k for k in GRID if k <= len(pool)]
    starts = build_starts(squared,max(ks))
    scales, prototypes = [], {}
    for k in ks:
        idx,u,loss,steps,converged = solve_scale(squared,starts[:k])
        medoids = pool[idx]
        y = u.argmax(axis=1)
        assert np.array_equal(y[medoids],np.arange(k))
        distances = full_tv[np.ix_(medoids,medoids)]
        min_distance = distances[np.triu_indices(k,1)].min()
        row = dict(k=k, XB=loss/(n*min_distance**2), loss=loss, steps=steps,
                   converged=converged, **quality(full_tv,y))
        prototypes[k] = idx
        scales.append(row)
        # Grid is increasing; the C10 choice cannot be superseded by a larger k.
        if row['sil']>0 and row['c10']>=.90-1e-12 and row['bigq']<=.10+1e-12:
            break
    row, rule = choose(scales)
    idx = prototypes[row['k']]
    u,_ = memberships(squared,idx)
    assert np.isfinite(u).all() and np.allclose(u.sum(axis=1),1)
    return Fit(u,pool[idx],u.argmax(axis=1),row,scales,rule)


def fit_counts(counts):
    counts = old.validate(counts)
    if counts.shape[1] not in (4,14):
        raise ValueError('Expected four or fourteen named ballot positions')
    full_tv = old.exact_matrix(counts,old.atom(counts.shape[1]))
    return full_tv, fit_tv(full_tv)
