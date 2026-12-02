from pathlib import Path
import sys
from itertools import combinations
from functools import lru_cache
from collections import defaultdict

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0, str(AREA / "cluster_margins"))
import experiment as cm
from margin_rule import old, np, pd, margins, simple, screen, dimension
from solver import family_size
from numba import njit


def partial(bits):
    if not bits:
        yield ()
        return
    first, *rest = bits
    for s in partial(rest):
        yield s
        yield tuple(sorted((*s, first)))
        for b in s:
            yield tuple(sorted((*(x for x in s if x != b), b | first)))


def bank(c, prior):
    d = c.shape[1]
    atoms = old.atom(d)
    if d == 4:
        states = set(partial(atoms))
    else:
        allbits = sum(atoms)
        small = [
            atoms[j]
            for j in np.argsort((c / c.sum(1, keepdims=True)).mean(0), kind="stable")[
                :5
            ]
        ]
        rest = set(atoms) - set(small)
        states = {tuple(sorted((*rest, *p))) for p in partial(small)}
        for a, b in combinations(atoms, 2):
            others = set(atoms) - {a, b}
            states.update([tuple(sorted(others)), tuple(sorted((*others, a | b)))])
        for h in (1, 2, 3):
            for v in combinations(atoms, h):
                s = sum(v)
                states.add(tuple(sorted((s, allbits ^ s))))
                if h <= 2:
                    states.add(v)
        states.update(prior)
        states.update(simple(c).values())
    return {s for s in states if 0 < dimension(s, d) < d - 1}


def coarser(fine, s):
    active = sum(s)
    return (
        all(not b & active or any((b & a) == b for a in s) for b in fine)
        and (active & sum(fine)) == active
    )


@njit(cache=True)
def witness(F, W, y, core):
    for i in range(len(y)):
        if core[i]:
            for j in range(i):
                if (
                    core[j]
                    and y[i] != y[j]
                    and F[i, j] > 0.10 + 1e-12
                    and W[i, j] <= 0.02 + 1e-12
                ):
                    return i, j
    return -1, -1


def search(c, F, y, core, prior):
    d = c.shape[1]
    S = bank(c, prior)
    ix = np.random.default_rng(481020).permutation(len(c))[:128]
    Fp = F[np.ix_(ix, ix)]
    yp = y[ix]
    cp = c[ix]
    mp = margins(Fp, yp)
    sup = mp > 0.02 + 1e-12
    decisions = {}
    pruned = []
    ranks = defaultdict(list)
    for s in sorted(S, key=lambda s: (-len(s), s)):
        ancestor = next(((v, p) for v, p in pruned if coarser(v, s)), None)
        if ancestor:
            v, p = ancestor
            decisions[s] = dict(status="descendant", witness=p, ancestor=v)
            continue
        W = old.exact_matrix(cp, s)
        a, b = witness(Fp, W, yp, core[ix])
        if a >= 0:
            p = (int(ix[a]), int(ix[b]))
            decisions[s] = dict(status="witness", witness=p)
            pruned.append((s, p))
            continue
        m = margins(W, yp)
        lost = int(np.sum(m[sup] <= 1e-12))
        drop = np.quantile(np.maximum(0, mp[sup] - m[sup]), 0.95) if sup.any() else 0
        ranks[dimension(s, d)].append((lost, drop, s))
        decisions[s] = dict(status="budget", lost_panel=lost, drop_panel=drop)
    candidates = (
        {v[-1] for vals in ranks.values() for v in vals}
        if d == 4
        else {min(ranks[k])[-1] for k in sorted(ranks)[:8]}
        | {s for s in prior if decisions[s]["status"] == "budget"}
    )
    return decisions, candidates


def assignments(F, W, y, z, base_margin):
    a = margins(F, z)
    b = margins(W, z)
    wrong = (
        ((base_margin > 0.02 + 1e-12) & ((a <= 1e-12) | (b <= 1e-12)))
        | ((a > 0.02 + 1e-12) & (b <= 1e-12))
        | ((b > 0.02 + 1e-12) & (a <= 1e-12))
    )
    restored = []
    groups = [np.flatnonzero(z == h) for h in range(z.max() + 1)]
    for i in np.flatnonzero(wrong & (a > -0.02 + 1e-12) & (b > -0.02 + 1e-12)):
        own = groups[z[i]]
        own = own[own != i]
        former = np.flatnonzero(y == y[i])
        former = former[former != i]
        if len(own) < 2 or not len(former):
            continue
        if (
            np.quantile(F[i, own], 0.90)
            > np.quantile(F[i, former], 0.90) - 0.01 + 1e-12
        ):
            continue

        def medgap(D):
            return min(
                np.median(D[i, g]) for h, g in enumerate(groups) if h != z[i]
            ) - np.median(D[i, own])

        if min(medgap(F), medgap(W)) > 0.02 + 1e-12:
            restored.append(int(i))
    return int(wrong.sum()), restored
