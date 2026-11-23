"""Disjoint precinct folds; conditional ablation, attenuation and pair pooling."""

import argparse, json
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from model import (
    KEYS,
    MODELS,
    assess,
    distributions,
    draw,
    fits,
    old,
    path,
    project,
    read,
    save,
    shares,
    which_pair,
)


def run(tables, key):
    f, c, p, names = read(tables, key)
    k = json.loads((old.ROOT / "results" / key / "locked.json").read_text())["k"]
    result = []
    allrows = []
    maps = []
    for fold, (train, test) in enumerate(
        KFold(3, shuffle=True, random_state=78441).split(c)
    ):
        ct = c[test]
        pt = p[test]
        F = old.dist(pt)
        u = np.triu_indices(len(test), 1)
        partners = [which_pair(c[train], j) for j in range(c.shape[1])]
        specs = ["full"]
        namespec = {}
        for j, l in enumerate(partners):
            a, b = sorted([j + 1, l + 1])
            namespec[j + 1] = [f"drop_{j+1}", f"soft_{j+1}", f"pool_{a}.{b}"]
            specs.extend(namespec[j + 1])
        specs = sorted(set(specs))
        base = {}
        stats = {}
        for spec in specs:
            D = old.dist(project(pt, spec))
            loss = F[u] - D[u]
            for alg, _, y, md in fits(D, [k]):
                q = assess(F, y, md)
                base[spec, alg] = y
                stats[spec, alg] = dict(
                    **q, loss99=np.quantile(loss, 0.99), loss=loss.mean()
                )
        for model in MODELS:
            for rep in range(6):
                z = shares(
                    draw(
                        ct,
                        110000 + 100 * fold + rep + 10000 * (model == "multi"),
                        model,
                    )
                )
                for spec in specs:
                    D = old.dist(project(z, spec))
                    for alg, _, yy, md in fits(D, [k]):
                        ari, match, peer, gj = distributions(base[spec, alg], yy)
                        allrows.append(
                            dict(
                                fold=fold,
                                model=model,
                                rep=rep,
                                spec=spec,
                                algorithm=alg,
                                ari=ari,
                                retention=match.mean(),
                                peer=np.nanmean(peer),
                                groupJ=np.median(gj),
                            )
                        )
        raw = pd.DataFrame(allrows).query("fold==@fold")
        means = raw.groupby(["algorithm", "model", "spec"]).mean(numeric_only=True)
        for j, ops in namespec.items():
            for op, spec in zip(["drop", "soft", "pool"], ops):
                for alg in old.ALG:
                    st = stats[spec, alg]
                    ref = stats["full", alg]
                    row = dict(
                        fold=fold,
                        j=j,
                        name=names[j - 1],
                        operation=op,
                        spec=spec,
                        partner=partners[j - 1] + 1,
                        algorithm=alg,
                        k=k,
                        loss99=st["loss99"],
                        loss=st["loss"],
                        **{
                            "delta_" + m: st[m] - ref[m]
                            for m in ["own", "sil", "q95", "largest"]
                        },
                    )
                    for model in MODELS:
                        d = means.loc[alg, model, spec] - means.loc[alg, model, "full"]
                        row.update(
                            {
                                model + "_" + m: d[m]
                                for m in ["ari", "retention", "peer", "groupJ"]
                            }
                        )
                    result.append(row)
        save(path(key) / "feature_folds.csv", result)
        save(path(key) / "feature_draws.csv", allrows)
        print(key, fold, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tables")
    parser.add_argument("keys", nargs="*", default=KEYS)
    args = parser.parse_args()
    for key in args.keys:
        run(args.tables, key)
