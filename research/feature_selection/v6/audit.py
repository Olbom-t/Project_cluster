"""Independent checks on frozen results, conditional covariance, starts and prediction."""

import sys, json, hashlib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from model import (
    KEYS,
    MODELS,
    adjusted_rand_score,
    distributions,
    fits,
    old,
    path,
    read,
    save,
    which_pair,
)


def random_fit(D, k, seed):
    rng = np.random.default_rng(seed)
    md = rng.choice(len(D), k, replace=False)
    for _ in range(200):
        y = D[:, md].argmin(1)
        y[md] = np.arange(k)
        new = md.copy()
        for g, j in enumerate(md):
            ix = np.flatnonzero(y == g)
            cost = D[np.ix_(ix, ix)].sum(1)
            i = cost.argmin()
            if cost[i] + 1e-12 < cost[ix == j][0]:
                new[g] = ix[i]
        if np.array_equal(new, md):
            return y, md
        md = new
    raise ArithmeticError("start did not converge")


def run(tables, key):
    out = path(key)
    source = old.ROOT / "results" / key
    frame, c, p, names = read(tables, key)
    F = old.dist(p)
    cfg = json.loads((source / "locked.json").read_text())
    k = cfg["k"]
    y, md = old.fit(F, k, cfg["algorithm"])
    prev = pd.read_csv(source / "primary.csv")
    assert np.array_equal(y, prev.cluster) and np.array_equal(frame.uik, prev.uik)
    ref = pd.read_csv(source / "all_repeats.csv").query('spec=="full"')
    checks = []
    for model in MODELS:
        for r in ref[ref.model == model].itertuples():
            q, _ = old.noise(c, 21000 + 1000 * (model == "multi") + r.rep, model)
            z, _ = old.fit(old.dist(q), k, cfg["algorithm"])
            ari = adjusted_rand_score(y, z)
            checks.append(
                dict(
                    model=model,
                    rep=r.rep,
                    saved=r.ari,
                    recomputed=ari,
                    abs_error=abs(r.ari - ari),
                )
            )
    save(out / "v5_replay.csv", checks)
    starts = []
    for seed in range(12):
        z, m = random_fit(F, k, 98240 + seed)
        a, matched, peer, groups = distributions(y, z)
        starts.append(
            dict(
                seed=seed,
                k=k,
                ari=a,
                match=matched.mean(),
                peer=np.nanmean(peer),
                own=F[np.arange(len(z)), m[z]].mean(),
                v5_own=F[np.arange(len(y)), md[y]].mean(),
            )
        )
    save(out / "starts.csv", starts)
    v = c.sum(1)
    mom = []
    for loc in [np.argmin(v), np.argsort(v)[len(v) // 2], np.argmax(v)]:
        n = int(v[loc])
        h = max(1, int(np.rint(0.95 * n)))
        raw = c[loc]
        pr = p[loc]
        B = np.diag(pr) - np.outer(pr, pr)
        for model in MODELS:
            cov = B / h * ((n - h) / (n - 1) if model == "hyper" and n > 1 else 1.0)
            rng = np.random.default_rng(87432)
            x = (
                rng.multivariate_hypergeometric(raw, h, size=20000)
                if model == "hyper"
                else rng.multinomial(h, pr, size=20000)
            ) / h
            obs = np.cov(x, rowvar=False)
            mom.append(
                dict(
                    uik=frame.uik.iloc[loc],
                    N=n,
                    h=h,
                    model=model,
                    fpc=(n - h) / max(1, n - 1),
                    trace=np.trace(cov),
                    empirical_trace=np.trace(obs),
                    mean_max=np.abs(x.mean(0) - pr).max(),
                    matrix_relative=np.linalg.norm(obs - cov)
                    / max(np.linalg.norm(cov), 1e-15),
                )
            )
    save(out / "moments.csv", mom)
    pred = []
    for fold, (tr, te) in enumerate(
        KFold(3, shuffle=True, random_state=78441).split(p)
    ):
        for j in range(p.shape[1]):
            partner = which_pair(c[tr], j)
            mass = p[:, [j, partner]].sum(1)
            r = p[tr, j].sum() / max(1e-15, mass[tr].sum())
            keep = np.delete(p, j, axis=1)
            total = keep.sum(1)
            x = np.divide(
                keep,
                total[:, None],
                out=np.full_like(keep, 1 / keep.shape[1]),
                where=total[:, None] > 0,
            )
            D = old.dist(x[tr])
            test = x[te]
            mean = p[tr, j].mean()
            denom = ((p[te, j] - mean) ** 2).sum()
            ridge = Ridge(alpha=0.1).fit(np.sqrt(x[tr]), p[tr, j])
            other_null = np.sum((p[te, partner] - p[tr, partner].mean()) ** 2)
            for alg, _, z, m in fits(D, [12]):
                lab = cdist(test, x[tr][m], "cityblock").argmin(1)
                n = np.bincount(z)
                trainmeans = np.bincount(z, weights=p[tr, j]) / n
                pred.append(
                    dict(
                        j=j + 1,
                        name=names[j],
                        fold=fold,
                        algorithm=alg,
                        partner=partner + 1,
                        null=denom,
                        sse_type=((p[te, j] - trainmeans[lab]) ** 2).sum(),
                        sse_ridge=(
                            (ridge.predict(np.sqrt(test)) - p[te, j]) ** 2
                        ).sum(),
                        sse_pair=((mass[te] * r - p[te, j]) ** 2).sum(),
                        sse_reverse=((mass[te] * (1 - r) - p[te, partner]) ** 2).sum(),
                        reverse_null=other_null,
                        between=np.average((trainmeans - mean) ** 2, weights=n),
                        within=np.mean((p[tr, j] - trainmeans[z]) ** 2),
                    )
                )
    save(out / "prediction.csv", pred)
    print(key, "max ARI error", max(r["abs_error"] for r in checks), flush=True)


if __name__ == "__main__":
    for key in KEYS:
        run(sys.argv[1], key)
