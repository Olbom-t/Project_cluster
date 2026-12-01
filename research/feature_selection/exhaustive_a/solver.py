"""Exact branch and bound for partial partitions of the named ballot positions."""

from math import comb
from collections import deque
import numpy as np
from numba import njit


def dimension(s, d):
    return len(s) - int(sum(s) == (1 << d) - 1)


def family_size(d):
    bell = [1]
    for k in range(d + 1):
        bell.append(sum(comb(k, j) * bell[j] for j in range(k + 1)))
    return bell[-1] - (d + 1) - 2


def children(s):
    for i, a in enumerate(s):
        if a.bit_count() == 1:
            yield s[:i] + s[i + 1 :]
        for j in range(i):
            yield tuple(sorted((*s[:j], *s[j + 1 : i], *s[i + 1 :], s[j] | a)))


@njit(cache=True)
def compare(c, totals, ix, bin_for_col, bins):
    # Return one counterexample immediately, or an exact maximizing pair.
    work = np.empty(bins, np.int64)
    best, base, left, right = 0, totals[ix[0]] * totals[ix[1]], ix[0], ix[1]
    for a in range(1, len(ix)):
        i = ix[a]
        for b in range(a):
            j = ix[b]
            work[:] = 0
            loss = 0
            for f, group in enumerate(bin_for_col):
                if group == -2:  # retained singleton cancels identically
                    continue
                z = c[i, f] * totals[j] - c[j, f] * totals[i]
                loss += abs(z)
                if group >= 0:
                    work[group] += z
            for value in work:
                loss -= abs(value)
            den = totals[i] * totals[j]
            if 25 * loss > den:
                return False, i, j, loss, 2 * den
            if loss * base > best * den:
                best, base, left, right = loss, den, i, j
    return True, left, right, best, 2 * base


def exact_search(counts):
    values = np.asarray(counts)
    if values.ndim != 2 or not (2 <= values.shape[1] <= 14) or len(values) < 2:
        raise ValueError("Expected at least two rows and 2–14 named positions")
    if (
        not np.issubdtype(values.dtype, np.integer)
        or values.min() < 0
        or 2 * int(values.max()) ** 4 > np.iinfo(np.int64).max
    ):
        raise ValueError("Counts exceed the supported exact integer range")
    c = np.ascontiguousarray(values, dtype=np.int64)
    n, d = c.shape
    totals = c.sum(1)
    if (
        n < 2
        or d < 2
        or totals.min() <= 0
        or 2 * int(totals.max()) ** 4 > np.iinfo(np.int64).max
    ):
        raise ValueError("Input outside the proven integer arithmetic range")
    # Extremal precincts provide cheap early witnesses; only full scans can pass.
    p = c / totals[:, None]
    panel = np.unique(np.r_[p.argmin(0), p.argmax(0), np.arange(min(12, n))])
    full_rows = np.arange(n)
    root = tuple(1 << j for j in range(d))
    seen = {root}
    queue = deque([root])
    visited = {}
    while queue:
        s = queue.popleft()
        for z in children(s):
            if z in seen or dimension(z, d) < 1:
                continue
            seen.add(z)
            mapping = np.full(d, -1, np.int64)
            bins = 0
            for block in z:
                if block.bit_count() == 1:
                    mapping[block.bit_length() - 1] = -2
                else:
                    for j in range(d):
                        if block & (1 << j):
                            mapping[j] = bins
                    bins += 1
            r = compare(c, totals, panel, mapping, bins)
            if r[0]:
                r = compare(c, totals, full_rows, mapping, bins)
            visited[z] = r
            if r[0]:
                queue.append(z)
    return visited
