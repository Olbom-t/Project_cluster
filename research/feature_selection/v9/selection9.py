import time
import numpy as np
import pandas as pd
from scipy.stats import t
from search import (
    MODELS,
    ROOT,
    atom,
    coords,
    dist,
    fit,
    fit_grid,
    name,
    overlap,
    project,
    screen,
    seed,
    stage_a,
    v,
)
from method import selection
from sklearn.metrics import adjusted_rand_score


def make_plan(c, offset=0, audit=False):
    c = np.asarray(c)
    if c.ndim != 2 or not 2 <= c.shape[1] <= 14 or not 60 <= len(c) <= 5000:
        raise ValueError(
            "Research search requires 60–5000 precincts and 2–14 coordinates"
        )
    if not np.issubdtype(c.dtype, np.integer) or np.any(c < 0) or np.any(c.sum(1) <= 0):
        raise ValueError(
            "Positive row totals of nonnegative integer counts are required"
        )
    tr = v.panels(len(c))[0]
    # Small reproducible search panel. Final fits and confirmatory comparisons use all records.
    if len(tr) > 144:
        tr = np.sort(np.random.default_rng(71838).choice(tr, 144, replace=False))
    a = c[tr]
    p = stage_a.shares(a)
    d = p.shape[1]
    base = selection(c, base=441000 + offset, grid=[3, 5, 8, 12], reps=8)
    candidates, features, universe = screen(a, base)
    bits = atom(d)
    F = dist(p)
    i, j = np.triu_indices(len(p), 1)
    ss = list(dict.fromkeys([bits] + list(candidates.loc[candidates.short, "s"])))
    # Exhaustive finalist audit on small alphabets: refit every partition, not only proxy winners.
    if d <= 6:
        ss = list(dict.fromkeys(ss + list(universe)))
    ks = [k for k in [3, 5, 8, 12] if k <= base[1]]
    noises = [
        stage_a.shares(stage_a.draw(a, seed(445000 + offset, m, r), m))
        for m in MODELS
        for r in range(3)
    ]
    set_short = set(candidates.loc[candidates.short, "s"])
    rows = []
    for s in ss:
        X = project(p, s)
        D = dist(X)
        labels = {}
        obs = {}
        for ident, (y, md) in fit_grid(D, ks):
            vals = F[i, j][y[i] == y[j]]
            q = np.quantile(vals, 0.95)
            G = F[:, md].copy()
            own = G[np.arange(len(y)), y]
            G[np.arange(len(y)), y] = np.inf
            gap = (G.min(1) - own).mean()
            labels[ident] = y
            obs[ident] = [q, gap, []]
        for z in noises:
            for ident, (y, _) in fit_grid(dist(project(z, s)), ks):
                obs[ident][2].append(overlap(labels[ident], y)[0])
        for (alg, k), (q, gap, ari) in obs.items():
            rows.append(
                dict(
                    s=s,
                    dim=coords(s, d),
                    alg=alg,
                    k=k,
                    Q=q,
                    gap=gap,
                    H=np.mean(ari[:3]),
                    M=np.mean(ari[3:]),
                    S=min(np.mean(ari[:3]), np.mean(ari[3:])),
                    loss=universe[s][0],
                    short=s in set_short,
                )
            )
    z = pd.DataFrame(rows)

    # One rule for every representation, including the full profile. Stabilize the
    # common maximum k on the full profile before comparing representations.
    def resolution_winner(g):
        ranks = pd.DataFrame({"Q": g.Q, "S": -g.S}).rank(method="min")
        return (
            g.assign(worst=ranks.max(axis=1), best=ranks.min(axis=1))
            .sort_values(["worst", "best", "k", "Q", "alg"])
            .iloc[0]
        )

    full_grid = z[z.s.map(lambda s: s == bits)]
    cap = max(ks)
    while True:
        champion = resolution_winner(full_grid[full_grid.k <= cap])
        if champion.k == cap:
            break
        cap = int(champion.k)
    base = champion.alg, int(champion.k)
    limited = z[z.k <= cap]
    adapt = pd.DataFrame(
        [resolution_winner(g) for _, g in limited.groupby("s", sort=False)]
    )
    fixed = limited[(limited.alg == base[0]) & (limited.k == base[1])]
    ref = fixed[fixed.s.map(lambda x: x == bits)].iloc[0]
    curve = []
    finals = []
    skips = []
    for mode, df in [("fixed", fixed), ("adaptive", adapt)]:
        g = df.copy()
        g["penalty"] = (
            (g.Q > ref.Q + v.eps(ref.Q)).astype(int)
            + (g.S < ref.S - 0.02).astype(int)
            + (g.gap < ref.gap - 0.01).astype(int)
        )
        for direction in ["geometry", "cluster"]:
            g["viol"] = (
                g.penalty + (g.loss > 0.02).astype(int)
                if direction == "geometry"
                else g.penalty
            )
            best = []
            for dim, sub in g[g.dim < d - 1].groupby("dim"):
                order = sub.sort_values(
                    ["viol", "S", "Q", "loss", "s"],
                    ascending=[True, False, True, True, True],
                )
                searched = order[order.short]
                if searched.empty:
                    continue
                proxy = searched.iloc[0]
                r = (order.iloc[0] if d <= 6 else proxy).to_dict()
                r.update(mode=mode, direction=direction)
                best.append(r)
                curve.append(r)
                if audit:
                    skips.append(
                        dict(
                            mode=mode,
                            direction=direction,
                            dim=dim,
                            miss=order.iloc[0].s != proxy.s,
                            Q_missed=order.iloc[0].Q - proxy.Q,
                            S_missed=order.iloc[0].S - proxy.S,
                            viol_missed=order.iloc[0].viol - proxy.viol,
                        )
                    )
            if not best:
                continue
            # Lock two trade-offs: smallest dimension among least violations, and best stability.
            order = sorted(
                best, key=lambda r: (r["viol"], r["dim"], -r["S"], r["Q"], r["s"])
            )
            second = min(
                best, key=lambda r: (r["viol"], -r["S"], r["Q"], r["dim"], r["s"])
            )
            finals.extend([order[0], second])
            # Always give a shallow joint reduction a route to confirmation.
            finals.append(best[-1])
    return (
        base,
        candidates,
        features,
        pd.DataFrame(curve),
        pd.DataFrame(
            finals,
            columns=sorted(
                set().union(*(r.keys() for r in finals))
                | {"mode", "direction", "s", "alg", "k"}
            ),
        ).drop_duplicates(["mode", "direction", "s", "alg", "k"]),
        pd.DataFrame(skips),
    )


def geometry(F, y, md, threshold, folds):
    n = len(y)
    size = np.bincount(y)
    gs = []
    allvals = []
    allfold = []
    own = F[np.arange(n), md[y]]
    averages = np.empty((n, len(md)))
    for g, m in enumerate(size):
        ix = np.where(y == g)[0]
        averages[:, g] = F[:, ix].mean(1)
        a, b = np.triu_indices(m, 1)
        vals = F[ix[a], ix[b]]
        # Endpoints share the same block partition for every candidate.
        block = (1 << folds[ix[a]]) | (1 << folds[ix[b]])
        gs.append((m, vals, block))
        if len(vals):
            allvals.append(vals)
            allfold.append(block)
    A = averages[np.arange(n), y] * size[y] / np.maximum(size[y] - 1, 1)
    averages[np.arange(n), y] = np.inf
    B = averages.min(1)
    sil = (B - A) / np.maximum(1e-12, np.maximum(A, B))
    sil[size[y] == 1] = 0
    vals = np.concatenate(allvals)
    blocks = np.concatenate(allfold)

    def calc(f):
        take = np.ones(n, bool) if f < 0 else folds != f
        bit = 0 if f < 0 else 1 << f
        qs = []
        sizes = []
        for m, vv, bb in gs:
            xx = vv if f < 0 else vv[(bb & bit) == 0]
            qs.append(np.quantile(xx, 0.95) if len(xx) else np.nan)
        sizes = np.bincount(y[take], minlength=len(gs))
        bad = ~np.isfinite(qs) | (np.asarray(qs) > threshold + 1e-12)
        subset = vals if f < 0 else vals[(blocks & bit) == 0]
        return [
            np.quantile(subset, 0.95),
            own[take].mean(),
            -sil[take].mean(),
            qs[size.argmax()],
            np.nanmax(qs),
            sizes[bad].sum() / sum(sizes),
        ]

    return np.array(calc(-1)), np.array([calc(f) for f in range(8)])


def quick(F, y, md):
    x = []
    for g in np.unique(y):
        ix = np.where(y == g)[0]
        i, j = np.triu_indices(len(ix), 1)
        x.append(F[ix[i], ix[j]])
    return np.quantile(np.concatenate(x), 0.95)


def neighbors(D):
    # Stable ordering resolves zero-distance ties, self excluded.
    np.fill_diagonal(D, np.inf)
    ix = np.argsort(D, axis=1, kind="stable")[:, :10].copy()
    np.fill_diagonal(D, 0)
    return ix


def run(c, offset=0, audit=False, export_curve=True, reps=24):
    c = np.asarray(c)
    start = time.perf_counter()
    base, screened, features, curve, finals, miss = make_plan(c, offset, audit)
    p = stage_a.shares(c)
    n, d = p.shape
    bits = atom(d)
    F = dist(p)
    y, md = fit(F, base)
    anchor = (bits, *base)
    folds = np.random.default_rng(62004).permutation(n) % 8
    threshold = quick(F, y, md) + v.eps(quick(F, y, md))
    ref, jref = geometry(F, y, md, threshold, folds)
    bounds = np.array(
        [
            v.eps(ref[0]),
            min(0.005, 0.05 * max(ref[1], 0.02)),
            0.02,
            v.eps(ref[3]),
            v.eps(ref[4]),
            0.02,
        ]
    )
    pairs = np.triu_indices(n, 1)
    kn0 = neighbors(F)
    labels = {anchor: y}
    results = {}
    if export_curve:
        jobs = curve.copy()
    else:
        jobs = finals.copy()
    jobs = pd.concat(
        [jobs, pd.DataFrame([dict(s=bits, alg=base[0], k=base[1])])]
    ).drop_duplicates(["s", "alg", "k"])
    keys = set(zip(finals.s, finals.alg, finals.k))
    gating = len(keys) or 1
    # Intersection-union noninferiority per finalist; Bonferroni across all locked finalists.
    alpha = 0.05 / gating
    for s, group in jobs.groupby("s", sort=False):
        D = F if s == bits else dist(project(p, s))
        knear = kn0 if s == bits else neighbors(D)
        local = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(kn0, knear)])
        loss = np.quantile(F[pairs] - D[pairs], 0.99) if s != bits else 0.0
        for r in group.itertuples():
            key = (s, r.alg, r.k)
            flag = key in keys
            z, cent = fit(D, (r.alg, r.k))
            labels[key] = z
            point = ref if key == anchor else None
            if flag or key == anchor:
                if key == anchor:
                    point, jack = ref, jref
                else:
                    point, jack = geometry(F, z, cent, threshold, folds)
                upper = (
                    point
                    - ref
                    + t.ppf(1 - alpha, 7) * np.sqrt(7) * (jack - jref).std(0)
                )
                passed = bool(np.all(upper <= bounds + 1e-12))
                extra = {
                    a: val
                    for a, val in zip(
                        [
                            "Q95",
                            "own",
                            "negative_sil",
                            "largest_Q95",
                            "worst_Q95",
                            "bad_share",
                        ],
                        point,
                    )
                }
                extra.update(
                    {
                        "upper_" + a: val
                        for a, val in zip(
                            [
                                "Q95",
                                "own",
                                "negative_sil",
                                "largest_Q95",
                                "worst_Q95",
                                "bad_share",
                            ],
                            upper,
                        )
                    }
                )
                why = ",".join(
                    a
                    for a, b in zip(
                        ["Q95", "own", "sil", "largest", "worst", "coverage"],
                        upper > bounds + 1e-12,
                    )
                    if b
                )
            else:
                q, gs, *_ = v.old.quality(F, z, cent)
                vv = [g["q95"] for g in gs]
                passed = False
                why = "screen_only"
                extra = dict(
                    Q95=q["q95"],
                    own=q["own"],
                    negative_sil=-q["sil"],
                    largest_Q95=vv[np.bincount(z).argmax()],
                    worst_Q95=np.nanmax(vv),
                    bad_share=sum(
                        g["n"]
                        for g in gs
                        if not np.isfinite(g["q95"]) or g["q95"] > threshold
                    )
                    / n,
                )
            results[key] = dict(
                s=s,
                alg=r.alg,
                k=r.k,
                dim=coords(s, d),
                cols=len(s),
                rank=np.linalg.matrix_rank(project(p, s) - project(p, s).mean(0)),
                loss99=loss,
                knn=local,
                geom=passed,
                gate=flag,
                reason=why,
                threshold=threshold,
                **extra,
            )
    # One independent realization stream shared by all tested representations.
    # Full diagnostics at every dimension use two paired repeats; shortlisted geometrically
    # admissible finalists receive all repeats. Geometry failures cannot be accepted.
    draws = {key: {m: [] for m in MODELS} for key in results}
    for m in MODELS:
        for i in range(reps):
            active = [
                key
                for key, r in results.items()
                if i < 2 or (r["gate"] and r["geom"]) or key == anchor
            ]

            x = stage_a.shares(stage_a.draw(c, seed(8000000 + offset, m, i), m))
            for s in set(key[0] for key in active):
                D = dist(project(x, s))
                for key in (k for k in active if k[0] == s):
                    z, _ = fit(D, key[1:])
                    ar, pj, _ = overlap(labels[key], z)
                    matched, _ = v.old.align(labels[key], z)
                    draws[key][m].append([ar, np.nan_to_num(pj).mean(), matched.mean()])
    for key, r in results.items():
        gains = []
        ni = True
        for m in MODELS:
            obs = np.asarray(draws[key][m])
            delta = obs - np.asarray(draws[anchor][m])[: len(obs)]
            lo = delta.mean(0) - t.ppf(1 - alpha, len(obs) - 1) * delta.std(
                0, ddof=1
            ) / np.sqrt(len(obs))
            r[m] = obs[:, 0].mean()
            r["peer_" + m] = obs[:, 1].mean()
            r["assigned_" + m] = obs[:, 2].mean()
            r["lo_" + m], r["lo_peer_" + m], r["lo_assigned_" + m] = lo
            r["reps"] = len(obs)
            gains.append(delta[:, 0].mean() >= 0.02 and lo[0] > 0)
            ni &= min(lo) >= -0.02 - 1e-12 and len(obs) == reps
        r["NI"] = ni
        r["gain"] = any(gains)
        r["alpha"] = alpha
    decisions = []
    for mode in ("fixed", "adaptive"):
        for direction in ("geometry", "cluster"):
            for strict in (False, True):
                matching = finals[
                    (finals["mode"] == mode) & (finals.direction == direction)
                ]
                valid = []
                for rr in matching.itertuples():
                    key = (rr.s, rr.alg, rr.k)
                    a = results[key]
                    if (
                        a["geom"]
                        and a["NI"]
                        and (not strict or a["gain"])
                        and (direction == "cluster" or a["loss99"] <= 0.02 + 1e-12)
                    ):
                        valid.append(key)
                winner = (
                    min(
                        valid,
                        key=lambda k: (
                            results[k]["dim"],
                            k[2],
                            -min(results[k]["hyper"], results[k]["multi"]),
                            results[k]["Q95"],
                            k,
                        ),
                    )
                    if valid
                    else anchor
                )
                decisions.append(
                    dict(
                        mode=mode,
                        direction=direction,
                        strict=strict,
                        s=winner[0],
                        alg=winner[1],
                        k=winner[2],
                        dim=results[winner]["dim"],
                        seconds=time.perf_counter() - start,
                    )
                )
    return dict(
        decisions=pd.DataFrame(decisions),
        curve=curve,
        search=screened,
        features=features,
        metrics=pd.DataFrame(results.values()),
        miss=miss,
        labels=labels,
        base=anchor,
        finals=finals,
    )
