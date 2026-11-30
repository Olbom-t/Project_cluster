"""Cross-fitted type concordance. Mask coordinates always follow the input ballot."""

from pathlib import Path
from itertools import combinations
from functools import lru_cache
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "oracle_limits"))
from generation_ol import old, np
from diptest import diptest
from sklearn.metrics import adjusted_rand_score
from scipy.stats import t
from numba import njit


def shares(x):
    return x / x.sum(1, keepdims=True)


@lru_cache(None)
def axes(d):
    eye = np.eye(d)
    return np.array([*eye, *(eye[i] - eye[j] for i, j in combinations(range(d), 2))])


def tree(c, seed=70221, depth=0, node=1):
    n, d = c.shape
    if depth == 2 or n < 12:
        return node
    p = shares(c)
    rng = np.random.default_rng([seed, node])
    a = axes(d)
    ps = []
    for _ in range(2):
        x = (p + rng.uniform(-0.5, 0.5, p.shape) / c.sum(1, keepdims=True)) @ a.T
        ps.append([diptest(np.ascontiguousarray(v))[1] for v in x.T])
    conservative = np.max(ps, axis=0)
    j = conservative.argmin()
    if conservative[j] > 0.05 / (3 * len(a)):
        return node
    axis = a[j]
    v = p @ axis
    u = np.sort(v)
    m = max(5, int(np.ceil(0.05 * n)))
    ix = np.arange(m, n - m + 1)
    ix = ix[u[ix] > u[ix - 1]]
    if not len(ix):
        return node
    sums = np.cumsum(u)
    score = sums[ix - 1] ** 2 / ix + (sums[-1] - sums[ix - 1]) ** 2 / (n - ix)
    k = ix[np.argmax(score)]
    threshold = (u[k] + u[k - 1]) / 2
    left = v < threshold
    return (
        axis,
        threshold,
        tree(c[left], seed, depth + 1, 2 * node),
        tree(c[~left], seed, depth + 1, 2 * node + 1),
    )


def leaves(model):
    return [model] if isinstance(model, int) else leaves(model[2]) + leaves(model[3])


def classify(model, p):
    if isinstance(model, int):
        return np.full(len(p), model, int)
    a, q, l, r = model
    return np.where(p @ a < q, classify(l, p), classify(r, p))


def ballot_split(c):
    rng = np.random.default_rng(70220)
    a = np.stack(
        [rng.multivariate_hypergeometric(row, int(row.sum() // 2)) for row in c]
    )
    return a, c - a


@lru_cache(None)
def bank(d):
    bits = old.atom(d)
    masks = {
        tuple(sorted((set(bits) - {a, b}) | {a + b})) for a, b in combinations(bits, 2)
    }
    if d <= 6:
        masks.update(s for k in range(1, d) for s in combinations(bits, k))
    else:
        masks.update(
            tuple(b for b in bits if b not in pair) for pair in combinations(bits, 2)
        )
    return sorted(s for s in masks if 0 < old.coords(s, d) < d - 1)


@njit(cache=True)
def concordance(D, z, levels):
    """Ranks of tied distances are averaged; omit the anchor's self pair."""
    out = np.zeros(len(levels))
    groups = np.zeros(len(levels))
    n = len(z)
    for i in range(n):
        ki = np.searchsorted(levels, z[i])
        order = np.argsort(D[i])
        w = 0
        b = 0
        credit = 0.0
        start = 0
        while start < n:
            end = start
            inside = 0
            outside = 0
            while end < n and D[i, order[start]] == D[i, order[end]]:
                j = order[end]
                if j != i:
                    if z[i] == z[j]:
                        inside += 1
                    else:
                        outside += 1
                end += 1
            credit += outside * (w + 0.5 * inside)
            w += inside
            b += outside
            start = end
        if w * b == 0:
            return np.full(len(levels), np.nan)
        groups[ki] += 1
        out[ki] += credit / (w * b)
    return out / groups


class Evidence:
    def __init__(self, train, a, b):
        self.model = tree(train)
        self.levels = np.array(sorted(leaves(self.model)))
        self.halves = (a, b)
        self.labels = [classify(self.model, shares(x)) for x in self.halves]
        self.ari = adjusted_rand_score(*self.labels)
        self.usable = (
            len(self.levels) > 1
            and self.ari >= 0.5
            and all(
                (np.bincount(z, minlength=8)[self.levels] >= 3).all()
                for z in self.labels
            )
        )
        self.full = old.atom(a.shape[1])
        self.base = self.score(self.full) if self.usable else None

    def distances(self, s):
        return [old.exact_matrix(c, s) for c in self.halves]

    def scores(self, Ds, ix=None, same=False):
        res = []
        for j, D in enumerate(Ds):
            z = self.labels[j if same else 1 - j]
            if ix is not None:
                D = D[np.ix_(ix, ix)]
                z = z[ix]
            per_class = concordance(D, z, self.levels)
            weights = np.bincount(z, minlength=8)[self.levels] / len(z)
            res.append(np.r_[per_class, per_class @ weights])
        return np.mean(res, axis=0)

    def score(self, s):
        return self.scores(self.distances(s))


def confirmation(e, nom):
    f = e.distances(e.full)
    g = e.distances(nom)
    dif = e.scores(g) - e.base
    ix = np.arange(len(g[0]))
    jk = np.array(
        [
            (e.scores(g, ix[ix % 8 != j]) - e.scores(f, ix[ix % 8 != j]))[-1]
            for j in range(8)
        ]
    )
    delta = dif[-1]
    lower = delta - t.ppf(0.95, 7) * np.sqrt(7) * jk.std()
    return dict(
        U=e.base[-1],
        delta=delta,
        lower=lower,
        worst=dif[:-1].min(),
        same_U=e.scores(f, same=True)[-1],
        same_delta=(e.scores(g, same=True) - e.scores(f, same=True))[-1],
    )


def feature_details(e):
    if not e.usable:
        return [], []
    d = len(e.full)
    # Independent-view variance components; cross-assignment halves are symmetrized.
    comp = []
    for x, z in zip(e.halves, e.labels[::-1]):
        p = shares(x)
        v = np.stack([p[z == k].mean(0) for k in e.levels])
        b = np.average(
            (v - p.mean(0)) ** 2, weights=[sum(z == k) for k in e.levels], axis=0
        )
        w = p.var(0) - b
        N = x.sum(1)
        valid = N > 1
        noise = (p[valid] * (1 - p[valid]) / (N[valid, None] - 1)).mean(0)
        comp.append([b, w, noise, np.ptp(v, axis=0)])
    b, w, noise, span = np.mean(comp, axis=0)
    single = {}
    rows = []
    for j in range(d):
        mask = tuple(v for v in e.full if v != 1 << j)
        diff = e.base - e.score(mask)
        single[j] = diff
        rows.append(
            dict(
                column=j + 1,
                B=b[j],
                W=w[j],
                noise=noise[j],
                within_corrected=w[j] - noise[j],
                signal_ratio=b[j] / max(1e-15, w[j]),
                span=span[j],
                conditional=diff[-1],
                most_affected=diff[:-1].max(),
            )
        )
    pairs = []
    for i, j in combinations(range(d), 2):
        mask = tuple(v for v in e.full if v not in (1 << i, 1 << j))
        joint = e.base - e.score(mask)
        pairs.append(
            dict(
                a=i + 1,
                b=j + 1,
                joint=joint[-1],
                interaction=(joint - single[i] - single[j])[-1],
                worst=joint[:-1].max(),
            )
        )
    return rows, pairs


def decide(raw, diagnostics=False):
    good = np.flatnonzero(raw.sum(1) >= 2)
    bits = old.atom(raw.shape[1])
    choice = bits
    nom = bits
    result = dict(
        valid=len(good),
        n_dev=0,
        n_test=0,
        folds=0,
        leaves=0,
        ref_ari=np.nan,
        reference=False,
        U=np.nan,
        same_U=np.nan,
        delta=np.nan,
        same_delta=np.nan,
        lower=np.nan,
        worst=np.nan,
        nom_maxloss=np.nan,
        nom_loss99=np.nan,
        nom_rec=np.nan,
        dev_delta=np.nan,
        status="insufficient_rows",
    )
    features, pairs = [], []
    if len(good) < 45:
        return choice, nom, result, features, pairs
    idx = np.random.default_rng(70219).permutation(good)
    n = min(360, 2 * len(idx) // 3)
    data = raw[idx[: n + min(180, len(idx) - n)]]
    a, b = ballot_split(data)
    dev = data[:n]
    folds = np.arange(n) % 3
    ev = [
        Evidence(dev[folds != v], a[:n][folds == v], b[:n][folds == v])
        for v in range(3)
    ]
    ev = [o for o in ev if o.usable]
    test = Evidence(dev, a[n:], b[n:])
    result.update(
        n_dev=n,
        n_test=len(data) - n,
        folds=len(ev),
        leaves=len(test.levels),
        reference=test.usable,
        ref_ari=test.ari if len(test.levels) > 1 else np.nan,
        status="insufficient_folds",
    )
    if test.usable:
        result.update(
            U=test.base[-1], same_U=test.scores(test.distances(bits), same=True)[-1]
        )
        if diagnostics:
            features, pairs = feature_details(test)
    if len(ev) >= 2:
        candidates = []
        for s in bank(raw.shape[1]):
            dif = [e.score(s) - e.base for e in ev]
            if min(x[:-1].min() for x in dif) >= -0.05:
                candidates.append(
                    (
                        np.average(
                            [x[-1] for x in dif], weights=[len(e.halves[0]) for e in ev]
                        ),
                        s,
                    )
                )
        result["status"] = "no_candidate"
        if candidates:
            peak = max(x for x, s in candidates)
            best = [
                (old.losses(dev, s)["maxloss"], old.coords(s, raw.shape[1]), s, x)
                for x, s in candidates
                if x >= peak - 0.01
            ]
            _, _, nom, result["dev_delta"] = min(best)
            result["status"] = "unconfirmed_reference"
            if test.usable or diagnostics:
                loss = old.losses(raw, nom)
                result.update(
                    nom_maxloss=loss["maxloss"],
                    nom_loss99=loss["loss99"],
                    nom_rec=old.reconstruct(raw, nom),
                )
            if test.usable:
                result.update(confirmation(test, nom))
                gain = result["delta"] >= 0.02 and result["lower"] > 0
                geo = max(result["nom_maxloss"], result["nom_rec"]) <= 0.02 + 1e-12
                ok = (
                    result["lower"] > -0.02
                    and result["worst"] >= -0.05
                    and (gain or geo)
                )
                result["status"] = (
                    ("type_gain" if gain else "geometry")
                    if ok
                    else "failed_confirmation"
                )
                if ok:
                    choice = nom
    return choice, nom, result, features, pairs
