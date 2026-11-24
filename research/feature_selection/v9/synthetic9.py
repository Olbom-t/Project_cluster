import sys, time, json
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
from generators import sample
from selection9 import (
    run,
    project,
    atom,
    name,
    coords,
    groups,
    dist,
    fit,
    stage_a,
    overlap,
    MODELS,
    seed,
    v,
    ROOT,
)
from method import selection, select_features
from diagnostics import modality


def method_baselines(c, out, s):
    p = stage_a.shares(c)
    d = p.shape[1]
    tr = v.panels(len(c))[0]
    x = p[tr]
    bits = atom(d)
    dim = coords(s, d)
    target = min(d - 2, dim)
    D = dist(x)
    np.fill_diagonal(D, np.inf)
    nn = np.argsort(D, kind="stable", axis=1)[:, :7]
    ii = np.arange(len(tr))[:, None]
    W = np.zeros_like(D)
    width = max(np.median(D[ii, nn]), 1e-12)
    W[ii, nn] = np.exp(-((D[ii, nn] / width) ** 2))
    W = np.maximum(W, W.T)
    degree = W.sum(1)
    xc = x - np.average(x, axis=0, weights=degree)
    ls = 1 - (xc * (W @ xc)).sum(0) / np.maximum(
        1e-15, (degree[:, None] * xc**2).sum(0)
    )
    base = out["base"][1:]
    ans = {
        "full": (bits, base),
        "variance": (
            tuple(
                sorted(bits[j] for j in np.argsort(-x.var(0), kind="stable")[:target])
            ),
            base,
        ),
        "Laplacian": (
            tuple(sorted(bits[j] for j in np.argsort(ls, kind="stable")[:target])),
            base,
        ),
    }
    # Pure geometry greedy merging, same output dimension as the two filters.
    from search import expand

    u, w = np.triu_indices(len(tr), 1)
    F = dist(x)[u, w]
    z = bits
    while coords(z, d) > target:
        z = min(
            expand(z),
            key=lambda a: (np.quantile(F - dist(project(x, a))[u, w], 0.99), a),
        )
    ans["minTV"] = (z, base)
    old_ident = selection(c)
    old, *_ = select_features(c, old_ident)
    if old == "full":
        b = bits
    else:
        j, l = v.old.removed(old)
        b = tuple(
            sorted(
                [bit for bit in bits if bit not in (bits[j], bits[l])]
                + [bits[j] | bits[l]]
            )
        )
    ans["8.0-RC"] = (b, old_ident)
    ans["8.0-common"] = (b, base)
    return ans


def synth(sc, rep):
    start = time.perf_counter()
    c, y, targets = sample(sc, rep)
    out = run(c, export_curve=False, audit=True)
    folder = ROOT / "results" / "synthetic"
    folder.mkdir(exist_ok=True)
    decisions = out["decisions"]
    main = decisions.query(
        'mode=="adaptive" and direction=="cluster" and strict==False'
    ).iloc[0]
    methods = method_baselines(c, out, main.s)
    for row in decisions.itertuples():
        methods[f"9_{row.mode}_{row.direction}_" + ("gain" if row.strict else "NI")] = (
            row.s,
            (row.alg, row.k),
        )
    d = c.shape[1]
    p = stage_a.shares(c)
    F = dist(p)
    ij = np.triu_indices(len(c), 1)
    cache = {}
    dip, pvalue = modality(c)
    rows = []
    for method, (s, alg) in methods.items():
        if (s, alg) not in cache:
            X = project(p, s)
            D = dist(X)
            z, md = fit(D, alg)
            q, _, *_ = v.old.quality(F, z, md)
            stab = []
            for m in MODELS:
                ar = []
                for i in range(6):
                    pp = stage_a.shares(stage_a.draw(c, seed(35000000, m, i), m))
                    zz, _ = fit(dist(project(pp, s)), alg)
                    ar.append(overlap(z, zz)[0])
                stab.append(np.mean(ar))
            cache[s, alg] = (z, q, np.quantile(F[ij] - D[ij], 0.99), stab)
        z, q, loss, stab = cache[s, alg]
        blocks = [set(a) for a in groups(s, d)]
        targetsets = [{j + 1 for j in a} for a in targets]
        recovered = sum(b in blocks for b in targetsets)
        # Effective information about the noiseless generator when duplicate blocks map a latent simplex.
        latent = np.nan
        if sc in [2, 9, 10, 13]:
            ts = targetsets + [
                {j} for j in range(1, d + 1) if all(j not in b for b in targetsets)
            ]
            map_ = np.array([[len(a & b) / len(a) for b in blocks] for a in ts])
            latent = np.linalg.matrix_rank(map_[:-1] - map_[-1]) == len(ts) - 1
        collapsed = (
            all(
                any(t <= b for b in blocks) or all(t.isdisjoint(b) for b in blocks)
                for t in targetsets
            )
            if targetsets
            else None
        )
        rows.append(
            dict(
                sc=sc,
                rep=rep,
                method=method,
                s=name(s),
                dim=coords(s, d),
                cols=len(s),
                k=alg[1],
                algorithm=alg[0],
                truth=adjusted_rand_score(y, z) if y is not None else np.nan,
                parity_truth=adjusted_rand_score(y % 2, z) if sc == 12 else np.nan,
                hyper=stab[0],
                multi=stab[1],
                q95=q["q95"],
                sil=q["sil"],
                loss99=loss,
                correct_blocks=recovered,
                want=len(targetsets),
                all_blocks=(recovered == len(targetsets)) if targetsets else None,
                nuisance_collapsed=collapsed,
                latent_injective=latent,
                full=s == atom(d),
                modality_p=pvalue,
                seconds=time.perf_counter() - start,
            )
        )
    pd.DataFrame(rows).to_csv(folder / f"case_{sc}_{rep}.csv", index=False)
    out["miss"].assign(sc=sc, rep=rep).to_csv(
        folder / f"proxy_{sc}_{rep}.csv", index=False
    )
    m = out["metrics"].copy()
    m["s"] = m.s.map(name)
    m.assign(sc=sc, rep=rep).to_csv(folder / f"checks_{sc}_{rep}.csv", index=False)


if __name__ == "__main__":
    for sc in map(int, sys.argv[1:]):
        for r in range(12):
            synth(sc, r)
        print(sc, flush=True)
