"""Predictive selection among mixtures of compositional contrasts."""

from itertools import combinations
import numpy as np
from numba import njit
from scipy.special import ndtr
from scipy.stats import t


def directions(d):
    pairs = list(combinations(range(d), 2))
    return [(v,) for v in pairs] + [
        (a, b) for a, b in combinations(pairs, 2) if set(a).isdisjoint(b)
    ]


def coordinates(p, axes):
    return np.column_stack([p[:, i] - p[:, j] for i, j in axes])


@njit(cache=True)
def posterior(x, mu, var, pi):
    n, d = x.shape
    k = len(pi)
    log = np.zeros(n)
    prob = np.empty((n, k))
    for i in range(n):
        for g in range(k):
            v = np.log(max(pi[g], 1e-30))
            for a in range(d):
                v -= 0.5 * (
                    np.log(2 * np.pi * var[a]) + (x[i, a] - mu[g, a]) ** 2 / var[a]
                )
            prob[i, g] = v
        m = prob[i].max()
        prob[i] = np.exp(prob[i] - m)
        num = prob[i].sum()
        log[i] = m + np.log(num)
        prob[i] /= num
    return log, prob


@njit(cache=True)
def em(x, k):
    n, d = x.shape
    best = -np.inf
    best_mu = np.zeros((k, d))
    best_var = np.ones(d)
    best_pi = np.ones(k) / k
    for axis in range(d + int(d == 2)):
        score = x[:, axis % d].copy()
        if axis == d:
            score += x[:, 1]
        ix = np.argsort(score)
        mu = np.empty((k, d))
        for h in range(k):
            mu[h] = x[ix[min(n - 1, (2 * h + 1) * n // (2 * k))]]
        var = np.ones(d)
        pi = np.ones(k) / k
        prev = -np.inf
        for it in range(80):
            l, r = posterior(x, mu, var, pi)
            ll = l.mean()
            if ll > best:
                best = ll
                best_mu = mu.copy()
                best_var = var.copy()
                best_pi = pi.copy()
            if ll - prev < 1e-5:
                break
            prev = ll
            mass = r.sum(axis=0)
            pi = mass / n
            mu = (r.T @ x) / np.maximum(mass, 1e-15).reshape(k, 1)
            var = np.zeros(d)
            for g in range(k):
                for a in range(d):
                    var[a] += np.dot(r[:, g], (x[:, a] - mu[g, a]) ** 2) / n
            var = np.maximum(var, 0.025)
    return best_mu, best_var, best_pi


def nulls(x):
    scores = [-0.5 * (np.log(2 * np.pi) + x * x)]
    for v in (0.5, 0.9, 0.98):
        a = np.sqrt(3 * v)
        h = np.sqrt(1 - v)
        # Two-sided symmetry evaluates tail probabilities without cancellation.
        u = -abs(x)
        density = (ndtr((u + a) / h) - ndtr((u - a) / h)) / (2 * a)
        scores.append(np.log(np.maximum(density, 1e-300)))
    return np.stack(scores)


def compare(x, tr, va, ks, rotate=False):
    center = x[tr].mean(0)
    sd = np.maximum(x[tr].std(0), 1e-6)
    a = np.ascontiguousarray((x[tr] - center) / sd)
    b = np.ascontiguousarray((x[va] - center) / sd)
    ix = nulls(a).mean(1).argmax(0)
    null = nulls(b)
    flex = sum(null[z, :, j] for j, z in enumerate(ix))
    gauss = null[0].sum(1)
    if rotate and x.shape[1] > 1:
        _, V = np.linalg.eigh(a.T @ a / len(a))
        train = a @ V
        val = b @ V
        scale = np.maximum(train.std(0), 0.02)
        nt = nulls(train / scale)
        nv = nulls(val / scale)
        basis = nt.mean(1).argmax(0)
        proposed = sum(nt[q, :, j] for j, q in enumerate(basis)) - np.log(scale).sum()
        prior = nulls(a)
        if proposed.mean() > sum(prior[q, :, j].mean() for j, q in enumerate(ix)):
            flex = sum(nv[q, :, j] for j, q in enumerate(basis)) - np.log(scale).sum()
    out = {}
    for k in ks:
        mu, var, weights = em(a, k)
        ll, r = posterior(b, mu, var, weights)
        out[k] = (ll - flex, ll - gauss, weights.min(), r.argmax(1))
    return out


def select(c, known, alternate=False):
    p = c / c.sum(1, keepdims=True)
    axes = directions(c.shape[1])
    xs = {a: coordinates(p, a) for a in axes}
    n = len(p)
    perm = np.random.default_rng(820).permutation(n)
    dev = perm[: 2 * n // 3]
    test = perm[len(dev) :]
    folds = np.arange(len(dev)) % 3
    ks = sorted({known, 2, 3, 4})
    rows = []
    for a, x in xs.items():
        scores = np.zeros((len(ks), 2))
        for fold in range(3):
            va = dev[folds == fold]
            res = compare(x, dev[folds != fold], va, ks, alternate)
            for j, k in enumerate(ks):
                scores[j] += [v.sum() / len(dev) for v in res[k][:2]]
        rows.extend((a, k, *s) for k, s in zip(ks, scores))
    out = {}
    methods = (
        [("Rotated", 2), ("Single", 2)]
        if alternate
        else [("MV1", 2), ("GaussianNull", 3)]
    )
    for method, col in methods:
        for mode in ["known", "auto"]:
            pool = [
                r
                for r in rows
                if (mode == "auto" or r[1] == known)
                and (method != "Single" or len(r[0]) == 1)
            ]
            peak = max(r[col] for r in pool)
            a, k, *_ = min(
                (r for r in pool if r[col] >= peak - 0.01),
                key=lambda r: (len(r[0]), r[1], r[0]),
            )
            res = compare(xs[a], dev, test, [k], alternate)[k]
            v = res[col - 2]
            lo = v.mean() - t.ppf(0.95, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
            ok = v.mean() >= 0.02 and lo > 0 and res[2] >= 0.04
            mask = (
                tuple(sorted(i for pair in a for i in pair))
                if ok
                else tuple(range(c.shape[1]))
            )
            y = compare(xs[a], np.arange(n), np.arange(n), [k])[k][3] if ok else None
            out[method, mode] = dict(
                axes=str(a),
                nom_k=k,
                mask=mask,
                support=bool(ok),
                cv=next(r[col] for r in pool if r[:2] == (a, k)),
                test=v.mean(),
                lower=lo,
                weight=res[2],
                y=y,
            )
    return out
