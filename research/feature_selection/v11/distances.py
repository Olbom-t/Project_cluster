"""Full and projected TV using the same integer numerator before float division."""

from common import *
from numba import njit
from math import isqrt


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


@njit(cache=True)
def loss_vector(full, pooled, n):
    N = len(n)
    v = np.empty(N * (N - 1) // 2)
    nummax = 0
    k = 0
    for i in range(1, N):
        for j in range(i):
            delta = 0
            for a in range(full.shape[1]):
                delta += abs(full[i, a] * n[j] - full[j, a] * n[i])
            for a in range(pooled.shape[1]):
                delta -= abs(pooled[i, a] * n[j] - pooled[j, a] * n[i])
            nummax = max(nummax, delta)
            v[k] = delta / (2 * n[i] * n[j])
            k += 1
    return v, nummax


def losses(c, s):
    vv, nn = loss_vector(c, counts(c, s), c.sum(1))
    return dict(
        maxloss=vv.max(), loss99=np.quantile(vv, 0.99), nummax=int(nn), exact=nn == 0
    )


def order_matrix(F):
    u, w = np.triu_indices(len(F), 1)
    ix = np.argsort(F[u, w], kind="stable")
    return (
        F[u[ix], w[ix]],
        u[ix],
        w[ix],
        np.random.default_rng(97831).permutation(len(F)) % 8,
    )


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


def remap(s, order):
    return tuple(
        sorted(sum(1 << order[i] for i in range(len(order)) if b >> i & 1) for b in s)
    )


def backmap(s, order):
    return remap(s, list(np.argsort(order)))
