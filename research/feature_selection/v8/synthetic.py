import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
import time
from method import (
    ROOT,
    selection,
    select_features,
    assess,
    old,
    dist,
    fit,
    stage_a,
    overlap,
    seed,
    v,
    MODELS,
)


def generate(sc, rep):
    rng = np.random.default_rng(81100 + 100 * sc + rep)
    n = 180
    k = 4 if sc in [1, 4] else 3
    y = np.resize(np.arange(k), n)
    rng.shuffle(y)
    totals = rng.integers(80, 801, n)
    if sc == 1:
        p = 0.12 + np.eye(4)[y] * 0.52
    elif sc == 2:
        p = 0.15 + np.eye(3)[y] * 0.55
    elif sc == 4:
        p = np.column_stack(
            [
                0.32 + 0.30 * (y // 2),
                0.62 - 0.30 * (y // 2),
                0.005 + 0.05 * (y % 2),
                0.055 - 0.05 * (y % 2),
            ]
        )
    elif sc == 5:
        u = rng.random(n)
        p = np.column_stack(
            [0.12 + 0.42 * u, 0.60 - 0.42 * u, 0.13 + 0.07 * u, 0.15 - 0.07 * u]
        )
        y = None
    else:
        mass = {3: 0.35, 6: 0.02, 7: 0.16, 8: 0.55}[sc]
        u = rng.beta(0.4, 0.4, n)
        p = np.column_stack(
            [(0.26 + 0.22 * np.eye(3)[y]) * (1 - mass), mass * u, mass * (1 - u)]
        )
    c = np.stack([rng.multinomial(t, row) for t, row in zip(totals, p)])
    if sc == 2:
        last = c[:, -1]
        c = np.column_stack([c[:, :-1], last // 2, last - last // 2])
    assert (c >= 0).all() and np.array_equal(c.sum(1), totals)
    return c, y


def low_pairs(c):
    p = stage_a.shares(c)
    D = dist(p)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, axis=1, kind="stable")[:, :7]
    r = np.arange(len(c))[:, None]
    width = max(np.median(D[r, nn]), 1e-12)
    W = np.zeros_like(D)
    W[r, nn] = np.exp(-((D[r, nn] / width) ** 2))
    W = np.maximum(W, W.T)
    d = W.sum(1)
    centered = p - np.average(p, axis=0, weights=d)
    den = (d[:, None] * centered**2).sum(0)
    score = 1 - (centered * (W @ centered)).sum(0) / np.maximum(den, 1e-15)

    def pair(rank):
        return sorted(np.argsort(rank, kind="stable")[:2])

    return {"variance": pair(p.var(0)), "laplacian": pair(-score)}


def trial(sc, rep):
    start = time.perf_counter()
    c, y = generate(sc, rep)
    n, d = c.shape
    ident = selection(c)
    sp, cand, checks = select_features(c, ident)
    cons = sp if all(a["conservative"] for a in checks) else "full"
    b = c[v.panels(n)[0]]
    p = stage_a.shares(c)
    F = dist(p)
    ii = np.triu_indices(n, 1)
    specs = {
        "full": "full",
        "minimal": sp,
        "conservative": cons,
        "minTV": cand.iloc[0].spec,
    }
    for name, pair in low_pairs(b).items():
        for op in ["pool", "drop"]:
            specs[name + "_" + op] = old.maskid(op, pair)
    evidence = []
    labels = {}
    for name, s in specs.items():
        if s not in labels:
            yy, q, groups = assess(c, s, ident)
            loss = np.quantile(F[ii] - dist(p, s)[ii], 0.99)
            fixed = {}
            for m in MODELS:
                a = []
                for i in range(12):
                    x = stage_a.shares(stage_a.draw(c, seed(9480000, m, i), m))
                    zz, _ = fit(dist(x, s), ident)
                    a.append(overlap(yy, zz)[0])
                fixed[m] = np.mean(a)
            labels[s] = (yy, q, loss, fixed)
        yy, q, loss, fixed = labels[s]
        target = set([d - 2, d - 1]) if sc in [2, 3, 6, 7, 8] else set()
        touched = set(old.removed(s)) if s != "full" else set()
        informative = set(range(d)) - target if y is not None else set()
        evidence.append(
            dict(
                sc=sc,
                rep=rep,
                method=name,
                spec=s,
                algorithm=ident[0],
                k=ident[1],
                truth_ARI=adjusted_rand_score(y, yy) if y is not None else np.nan,
                fixed_H=fixed["hyper"],
                fixed_M=fixed["multi"],
                q95=q["q95"],
                loss99=loss,
                full=s == "full",
                retained=len(informative - touched) / len(informative)
                if informative
                else np.nan,
                wrong=bool(informative & touched),
                exact_target=(target == touched) if target else np.nan,
                dim=d - 1 if s == "full" else d - 2,
                rank=np.linalg.matrix_rank(v.project(p, s) - v.project(p, s).mean(0)),
                seconds=time.perf_counter() - start,
            )
        )
    checks_frame = pd.DataFrame(checks).assign(sc=sc, rep=rep, phase=["hold", "whole"])
    external = []
    yy = labels[sp][0]
    for m in MODELS:
        for r in range(3):
            x = stage_a.draw(c, seed(9490000, m, r), m)
            a = selection(x, base=9500000 + r * 1000)
            s, _, _ = select_features(x, a, base=9600000 + r * 20000)
            z, q, _ = assess(x, s, a)
            external.append(
                dict(
                    sc=sc,
                    rep=rep,
                    model=m,
                    draw=r,
                    spec=sp,
                    selected=s,
                    agreement=(s == sp),
                    same_parameters=a == ident,
                    ari=overlap(yy, z)[0],
                    truth_ARI=adjusted_rand_score(y, z) if y is not None else np.nan,
                )
            )
    out = ROOT / "results"
    for name, rows in [
        ("synth", evidence),
        ("synthchecks", checks_frame),
        ("synthouter", external),
    ]:
        pd.DataFrame(rows).to_csv(out / f"{name}_{sc}_{rep}.csv", index=False)
    print(sc, rep, sp, flush=True)


if __name__ == "__main__":
    for sc in range(1, 9):
        for rep in range(3):
            trial(sc, rep)
