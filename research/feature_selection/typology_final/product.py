"""Application entry point for ballot counts, automatically selected typology and reliability."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from study import HERE, old, quality, details, chance, branches
from explanation import decompose
from structure12 import evaluate, evaluate_outer, setting, key


def explain(x, F, y, names, keys, peers, arm, tree=None):
    info = details(x, F, y, names, keys, peers, arm, tree)
    effects = decompose(x, y, names)
    np.testing.assert_allclose(
        effects[names].sum(1, min_count=1), info["assignments"].margin, atol=2e-12
    )
    info["contributions"] = pd.concat(
        [keys[["source_line", "uik"]].reset_index(drop=True), effects], axis=1
    )
    return info


def fit_typology(counts, names, *, keys=None, seed_id=401, certify=False):
    """Four presidential or fourteen Duma positions in ballot order; no territorial fields."""
    x = old.validate(counts)
    names = list(names)
    if (
        len(names) != x.shape[1]
        or len(names) not in (4, 14)
        or len(set(names)) != len(names)
    ):
        raise ValueError("Expected four or fourteen distinct ballot positions")
    if keys is None:
        keys = pd.DataFrame(
            {"source_line": np.arange(1, len(x) + 1), "uik": np.arange(1, len(x) + 1)}
        )
    else:
        keys = keys[["source_line", "uik"]].reset_index(drop=True)
        if (
            len(keys) != len(x)
            or keys.isna().any().any()
            or keys.source_line.duplicated().any()
        ):
            raise ValueError("One row identifier is required for every count profile")
    president = len(names) == 4
    policy = json.loads((HERE / "deployment.json").read_text())
    mode = policy["president" if president else "duma"]["primary"]
    c, order = old.canonical(x, names)
    cfg = None
    tree = None
    if mode == "control":
        grid, labs = evaluate(c)
        chosen, reason = setting(grid)
        cfg = key(chosen)
        resolution = pd.DataFrame(
            [
                {
                    k: row[k]
                    for k in ("alg", "k", "q", "c10", "c15", "c20", "H", "M", "sil")
                }
                for row in grid
            ]
        )
        y = labs[cfg]
        used = list(range(len(names)))
    else:
        tree = branches(x)["joint"]
        y = tree.y
        used = tree.active
        reason = "coverage level " + str(tree.level)
        resolution = None
    F = old.exact_matrix(x, old.atom(len(names)))
    metrics = quality(F, y)
    replays = []
    peers = {}
    for m in ["hyper", "multi"]:
        vals = []
        for j in range(4, 16):
            raw = old.draw(
                c, 8121000 + seed_id * 1000 + j + 100000 * (m == "multi"), m
            )[:, np.argsort(order)]
            if mode == "control":
                canon, _ = old.canonical(raw, names)
                grid, labs = (
                    evaluate_outer(canon, cfg) if len(x) > 384 else evaluate(canon)
                )
                ident = key(setting(grid)[0])
                z = labs[ident]
            else:
                z = branches(raw)["joint"].y
            ari, J, _ = chance(y, z, 91000 + j)
            vals.append(J)
            replays.append(
                dict(
                    model=m,
                    rep=j,
                    k=len(np.unique(z)),
                    ari=ari,
                    J=J.mean(),
                    weak=(J < 0.5).mean(),
                )
            )
        peers[m] = np.mean(vals, axis=0)
    out = explain(x, F, y, names, keys, peers, mode, tree)
    out["replays"] = pd.DataFrame(replays)
    if resolution is not None:
        out["resolution"] = resolution.assign(
            selected=(resolution.alg == cfg[0]) & (resolution.k == cfg[1])
        )
    out["decision"] = dict(
        primary=mode,
        resolution_reason=reason,
        same_k_frequency=float((out["replays"].k == (y.max() + 1)).mean()),
        election="президент" if president else "Дума",
        algorithm=cfg[0] if cfg else "tree",
        k=int(y.max() + 1),
        features=[names[j] for j in used],
        **metrics,
    )
    if certify:
        from selection_api import fit_counts
        from solver import exact_search, dimension

        legacy = fit_counts(x, names, seed_id=seed_id)
        out["cm_candidates"] = legacy["certificates"]
        out["cm_decision"] = legacy["production"]
        out["cm_labels"] = keys.assign(group=legacy["production_labels"])
        hits = exact_search(x)
        out["ga1"] = pd.DataFrame(
            [
                {
                    "mask": old.name(s),
                    "dim": dimension(s, len(names)),
                    "reconstruction": old.reconstruct(x, s),
                }
                for s, r in hits.items()
                if r[0] and 0 < dimension(s, len(names)) < len(names) - 1
            ],
            columns=["mask", "dim", "reconstruction"],
        ).assign(certified=lambda a: a.reconstruction <= 0.02 + 1e-14)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed-id", type=int, default=401)
    parser.add_argument("--certify", action="store_true")
    a = parser.parse_args()
    f = pd.read_csv(a.csv)
    keys = f[["source_line", "uik"]]
    x = f.drop(columns=keys.columns)
    out = fit_typology(
        x.to_numpy(), list(x.columns), keys=keys, seed_id=a.seed_id, certify=a.certify
    )
    a.output.mkdir(exist_ok=True, parents=True)
    for name, value in out.items():
        p = a.output / name
        if isinstance(value, pd.DataFrame):
            value.to_csv(p.with_suffix(".csv"), index=False)
        else:
            p.with_suffix(".json").write_text(
                json.dumps(value, ensure_ascii=False, indent=2)
            )


if __name__ == "__main__":
    main()
