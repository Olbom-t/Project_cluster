from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import pdist, squareform, cdist
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent / "pilot1"))
from core import read_file
from cluster import alternate_medoids, medoids

FILES = {
    "01": "Алтайский край_дума.csv",
    "11": "Ростовская область_дума.csv",
    "12": "Ростовская область_президент.csv",
}
PROTOCOL = json.loads((ROOT / "protocol.json").read_text())
LEVELS = PROTOCOL["k"]
ALG = ["medoids", "hierarchy"]
FULL = "full"


def save(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False, float_format="%.12g")


def maskid(mode, indices):
    return mode + "_" + ".".join(str(j + 1) for j in sorted(indices))


def removed(spec):
    return (
        [] if "_" not in spec else [int(t) - 1 for t in spec.split("_")[1].split(".")]
    )


def allowed(row, base):
    """Geometry and size gates for either a series of candidates or one row."""
    own_margin = min(
        PROTOCOL["max_own_increase"], PROTOCOL["max_relative_own_increase"] * base.own
    )
    return (
        (row.own <= base.own + own_margin + 1e-12)
        & (row.q95 <= base.q95 + PROTOCOL["q95_margin"])
        & (row.sil >= base.sil - PROTOCOL["silhouette_margin"])
        & np.logical_not(row.giant)
        & (row.tiny <= 0.05)
    )


def repeat_counts(stage):
    prefix = "heldout" if stage == "hold" else "confirmation"
    return [(model, PROTOCOL[prefix + "_" + model]) for model in ("hyper", "multi")]


def reliability_weights(p, v):
    variance = p.var(0)
    model_variance = (p * (1 - p) / v[:, None]).mean(0)
    total = variance + model_variance
    return np.divide(variance, total, out=np.zeros_like(variance), where=total > 0)


def project(p, v, spec):
    if spec == FULL:
        return p
    if spec == "weighted":
        return p * reliability_weights(p, v)
    r = removed(spec)
    x = np.delete(p, r, axis=1)
    return np.column_stack((x, p[:, r].sum(1))) if spec.startswith("pool_") else x


def dist(x):
    return squareform(pdist(x, "cityblock")) * 0.5


def noise(c, seed, model):
    rng = np.random.default_rng(seed)
    v = c.sum(1)
    if model == "hyper":
        s = np.maximum(1, np.rint(0.95 * v).astype(int))
        z = np.array([rng.multivariate_hypergeometric(a, int(b)) for a, b in zip(c, s)])
    else:
        s = v
        z = np.array([rng.multinomial(int(b), a / b) for a, b in zip(c, v)])
    return z / s[:, None], s


def fit(D, k, alg):
    if alg == "medoids":
        try:
            return alternate_medoids(D, k)
        except RuntimeError:
            # Resolve equal-cost cycles in singular subcompositions by retaining
            # each incumbent unless the proposed medoid strictly reduces cost.
            centers = [D.sum(1).argmin()]
            nearest = D[centers[0]].copy()
            while len(centers) < k:
                nearest[centers] = -1
                centers.append(nearest.argmax())
                nearest = np.minimum(nearest, D[centers[-1]])
            centers = np.array(centers)
            while True:
                labels = D[:, centers].argmin(1)
                labels[centers] = np.arange(k)
                updated = centers.copy()
                for g, old in enumerate(centers):
                    ix = np.flatnonzero(labels == g)
                    costs = D[np.ix_(ix, ix)].sum(1)
                    i = costs.argmin()
                    if costs[i] + 1e-12 < costs[ix == old][0]:
                        updated[g] = ix[i]
                if np.array_equal(centers, updated):
                    return labels, centers
                centers = updated
    t = linkage(squareform(D, checks=False), method="average")
    raw = cut_tree(t, n_clusters=k).ravel()
    centers = medoids(D, raw)
    y = D[:, centers].argmin(1)
    y[centers] = np.arange(k)
    return y, centers


def align(y, z):
    ct = np.zeros((y.max() + 1, z.max() + 1), int)
    np.add.at(ct, (y, z), 1)
    a, b = linear_sum_assignment(-ct)
    mapping = np.full(ct.shape[1], -1)
    mapping[b] = a
    union = ct.sum(0)[None, :] + ct.sum(1)[:, None] - ct
    return mapping[z] == y, (ct / union).max(1)


def pairloss(D, F):
    ii = np.triu_indices(len(D), 1)
    loss = F[ii] - D[ii]
    close = D[ii] <= 0.05 + 1e-12
    return dict(
        loss=loss.mean(),
        loss99=np.quantile(loss, 0.99),
        lossmax=loss.max(),
        false_close=np.mean(F[ii][close] > 0.05 + 1e-12) if close.any() else np.nan,
    )


def quality(F, y, centers):
    sizes = np.bincount(y)
    n = len(y)
    di = F[:, centers]
    own = di[np.arange(n), y]
    di[np.arange(n), y] = np.inf
    margin = di.min(1) - own
    sums = []
    allvals = []
    groups = []
    global75 = np.quantile(F[np.triu_indices(n, 1)], 0.75)
    for g, size in enumerate(sizes):
        ix = np.flatnonzero(y == g)
        block = F[np.ix_(ix, ix)]
        sums.append(F[:, ix].mean(1))
        if size > 1:
            vals = block[np.triu_indices(size, 1)]
            allvals.append(vals)
            qs = np.quantile(vals, [0.5, 0.9, 0.95])
            v = vals.mean()
            strict = np.mean(vals <= 0.05 + 1e-12)
            mx = vals.max()
        else:
            qs = [np.nan] * 3
            v = strict = mx = np.nan
        groups.append(
            dict(
                cluster=g,
                n=size,
                mean=v,
                median=qs[0],
                q90=qs[1],
                q95=qs[2],
                maximum=mx,
                F5=strict,
                own=own[ix].mean(),
                gap=margin[ix].mean(),
                medoid=centers[g],
            )
        )
    means = np.stack(sums, axis=1)
    a = means[np.arange(n), y] * sizes[y] / np.maximum(1, sizes[y] - 1)
    means[np.arange(n), y] = np.inf
    b = means.min(1)
    sil = (b - a) / np.maximum(np.maximum(a, b), 1e-12)
    sil[sizes[y] == 1] = 0
    allv = np.concatenate(allvals)
    q = dict(
        own=own.mean(),
        own90=np.quantile(own, 0.9),
        sil=sil.mean(),
        gap=margin.mean(),
        negative_gap=np.mean(margin < 0),
        mean=allv.mean(),
        median=np.median(allv),
        q90=np.quantile(allv, 0.9),
        q95=np.quantile(allv, 0.95),
        F5=np.mean(allv <= 0.05 + 1e-12),
        largest=sizes.max() / n,
        tiny=sizes[sizes < 5].sum() / n,
        giant=any(r["n"] > n / 3 and r["q90"] >= global75 for r in groups),
        singletons=sum(sizes == 1),
    )
    return q, groups, own, margin, sil


def split(n):
    ix = np.random.default_rng(PROTOCOL["split_seed"]).permutation(n)
    t = 2 * n // 3
    return np.sort(ix[:t]), np.sort(ix[t:])


def stats_ari(a):
    return dict(
        ari=np.mean(a),
        sd=np.std(a, ddof=1),
        ari10=np.quantile(a, 0.1),
        ari90=np.quantile(a, 0.9),
    )


def grid(c, out):
    v = c.sum(1)
    p = c / v[:, None]
    F = dist(p)
    one = F.mean(0).min()
    fits = {}
    rows = []
    reps = {}
    for alg in ALG:
        for k in LEVELS:
            y, centers = fit(F, k, alg)
            fits[alg, k] = y
            q, *_ = quality(F, y, centers)
            rows.append(dict(algorithm=alg, k=k, compression=q["own"] / one, **q))
            reps[alg, k] = []
    for j in range(6):
        q, _ = noise(c, 3000 + j, "hyper")
        D = dist(q)
        for alg, k in fits:
            z, _ = fit(D, k, alg)
            reps[alg, k].append(adjusted_rand_score(fits[alg, k], z))
    for r in rows:
        r.update(stats_ari(reps[r["algorithm"], r["k"]]))
    z = pd.DataFrame(rows)
    eligible = z[
        (z.compression <= PROTOCOL["primary_compression"])
        & (~z.giant)
        & (z.tiny <= 0.05)
        & (z.sil > 0)
    ]
    fallback = eligible.empty
    if fallback:
        eligible = z
    best = eligible.loc[eligible.ari.idxmax()]
    ref = np.array(reps[best.algorithm, best.k])
    options = []
    for r in eligible.itertuples():
        diff = ref - np.array(reps[r.algorithm, r.k])
        if diff.mean() <= diff.std(ddof=1) / np.sqrt(len(diff)) + 1e-12:
            options.append(r)
    chosen = min(options, key=lambda r: (r.k, -r.sil, r.algorithm))
    save(out / "grid.csv", z)
    save(
        out / "grid_repeats.csv",
        [
            dict(algorithm=a, k=k, rep=i, ari=s)
            for (a, k), arr in reps.items()
            for i, s in enumerate(arr)
        ],
    )
    return chosen.algorithm, int(chosen.k), fallback


def feature_scores(c, k, alg):
    p = c / c.sum(1)[:, None]
    v = c.sum(1)
    n, d = p.shape
    out = []
    folds = list(KFold(4, shuffle=True, random_state=702).split(p))
    for j in range(d):
        # Close the remaining subcomposition to remove the direct identity p_j = 1 - sum(other).
        other = np.delete(p, j, axis=1)
        mass = other.sum(1)
        sub = np.divide(
            other,
            mass[:, None],
            out=np.full_like(other, 1 / (d - 1)),
            where=mass[:, None] > 0,
        )
        pred = np.zeros(n)
        ridge = np.zeros(n)
        null = np.zeros(n)
        partner = np.zeros((n, d))
        bss = wss = 0
        for tr, te in folds:
            tab = dist(sub[tr])
            y, med = fit(tab, k, alg)
            zz = cdist(sub[te], sub[tr][med], "cityblock").argmin(1)
            means = np.bincount(y, weights=p[tr, j]) / np.bincount(y)
            pred[te] = means[zz]
            null[te] = p[tr, j].mean()
            bss += np.sum(np.bincount(y) * (means - null[te][0]) ** 2)
            wss += np.sum((p[tr, j] - means[y]) ** 2)
            ridge[te] = (
                Ridge(alpha=0.1)
                .fit(np.sqrt(sub[tr]), p[tr, j])
                .predict(np.sqrt(sub[te]))
            )
            den = (p[tr] + p[tr, j, None]).sum(0)
            ratios = np.divide(p[tr, j].sum(), den, out=np.zeros(d), where=den > 0)
            partner[te] = (p[te] + p[te, j, None]) * ratios
        ss = np.sum((p[:, j] - null) ** 2)
        r2 = lambda y: 1 - np.sum((y - p[:, j]) ** 2) / max(ss, 1e-15)
        pair = np.array([r2(partner[:, t]) if t != j else -np.inf for t in range(d)])
        h = np.maximum(1, np.rint(0.95 * v))
        var = p[:, j].var()
        mv = (p[:, j] * (1 - p[:, j]) / v).mean()
        hv = (p[:, j] * (1 - p[:, j]) * (v - h) / (h * np.maximum(v - 1, 1))).mean()
        out.append(
            dict(
                j=j + 1,
                share=p[:, j].mean(),
                zero=np.mean(p[:, j] == 0),
                variance=var,
                hyper_var=hv,
                multi_var=mv,
                weight=var / (var + mv) if var + mv else 0,
                between=bss / (3 * n),
                within=wss / (3 * n),
                type_R2=r2(pred),
                sub_R2=r2(ridge),
                partner=pair.argmax() + 1,
                pair_R2=pair.max(),
                undefined_sub=int((mass == 0).sum()),
            )
        )
    return pd.DataFrame(out)
