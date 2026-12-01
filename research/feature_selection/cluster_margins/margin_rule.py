"""Empirical average-distance margins and feature nomination for CM1."""

from pathlib import Path
import sys
from itertools import combinations
import numpy as np
from numba import njit

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0, str(AREA / "exhaustive_a"))
from inputs import old, pd, src, IDS, real_dir
from solver import dimension, exact_search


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
def collisions(F, W, y, support):
    count = 0
    for i in range(len(y)):
        if support[i]:
            for j in range(i):
                if (
                    support[j]
                    and y[i] != y[j]
                    and F[i, j] > 0.10 + 1e-12
                    and W[i, j] <= 0.02 + 1e-12
                ):
                    count += 1
    return count


def operations(s):
    for a in s:
        if len(s) > 1:
            yield "omit", tuple(x for x in s if x != a)
    for a, b in combinations(s, 2):
        rem = tuple(x for x in s if x not in (a, b))
        yield "merge", tuple(sorted((*rem, a | b)))
        if rem:
            yield "omit_two", rem


def screen(c, labels):
    ix = np.random.default_rng(481020).permutation(len(c))[:128]
    x = c[ix]
    y = labels[ix]
    d = c.shape[1]
    atoms = old.atom(d)
    F = old.exact_matrix(x, atoms)
    m = margins(F, y)
    support = m > 0.02 + 1e-12
    log = {}
    nom = []

    def rank(s):
        r = log[s]
        return r["lost"], r["q95_margin_drop"], r["max_margin_drop"], s

    def level(parent, depth):
        possible = []
        for op, s in operations(parent):
            if depth == 2 and (
                op == "omit_two" or dimension(s, d) >= dimension(parent, d)
            ):
                continue
            if dimension(s, d) <= 0:
                continue
            if s not in log:
                W = old.exact_matrix(x, s)
                v = margins(W, y)
                delta = np.maximum(0, m[support] - v[support])
                log[s] = dict(
                    depth=depth,
                    operation=op,
                    parent=parent,
                    lost=int((v[support] <= 1e-12).sum()),
                    collisions=collisions(F, W, y, support),
                    n_core=int(support.sum()),
                    q95_margin_drop=np.quantile(delta, 0.95) if len(delta) else 0.0,
                    max_margin_drop=delta.max() if len(delta) else 0.0,
                )
            if dimension(s, d) < d - 1 and not log[s]["collisions"]:
                possible.append(s)
        if possible:
            best = min(possible, key=rank)
            nom.append(best)
            return best

    first = level(atoms, 1)
    if first:
        level(first, 2)
    return nom, log


def simple(c):
    p = c / c.sum(1, keepdims=True)
    atoms = old.atom(c.shape[1])
    out = {}
    for method, priority in [("mass", p.mean(0)), ("variance", p.var(0))]:
        a, b = [atoms[j] for j in np.argsort(priority, kind="stable")[:2]]
        s = set(atoms) - {a, b}
        if method == "mass":
            s.add(a | b)
        out[method] = tuple(sorted(s))
    return out
