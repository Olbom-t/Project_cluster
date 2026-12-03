"""One independent realization per preregistered mechanism; truth is scored after fitting."""

import numpy as np
import pandas as pd
from symmetric_rule import HERE, Space, old
from near_search import confirm
from structure12 import evaluate, key, setting, chance
from publish_decisions import external_verdict
from solver import family_size


def generate(number):
    rng = np.random.default_rng(202612031 + number)
    truth = None
    if number == 2:
        prob = rng.dirichlet(60 * np.array([0.34, 0.30, 0.20, 0.16]), size=150)
    else:
        centers = np.array(
            [
                [0.58, 0.27, 0.12, 0.03],
                [0.28, 0.53, 0.15, 0.04],
                [0.13, 0.14, 0.53, 0.20],
            ]
        )
        if number == 1:
            centers[1:] = [[0.15, 0.15, 0.65, 0.05], [0.15, 0.15, 0.05, 0.65]]
        truth = rng.permutation(np.repeat(np.arange(3), [72, 66, 12]))
        prob = centers[truth]
    raw = np.array([rng.multinomial(6000, p) for p in prob])
    return raw, truth


def evaluate_one(raw, fixed):
    c, order = old.canonical(raw)
    s = old.backmap((1, 2, 12), order)
    F = old.exact_matrix(c, old.atom(4))
    W = old.exact_matrix(c, s)
    if fixed:
        cfg = ("medoids", 2)
        ident = ("medoids", 3)
        y = old.fit(F, cfg)[0]
        z = old.fit(W, ident)[0]
    else:
        grid, labs = evaluate(c)
        cfg = key(setting(grid)[0])
        y = labs[cfg]
        grid, labs = evaluate(c, s)
        ident = key(setting(grid)[0])
        z = labs[ident]
    m = family_size(4)
    sp = Space(F, m)
    base = sp.describe(F, y)
    reduced = sp.describe(W, z)
    row = sp.compare(reduced, base)
    reverse = sp.compare(base, reduced)
    selftest = sp.compare(base, base)
    assert (
        not selftest["native"]
        and selftest["local_bad"] == 0
        and not (reverse["native"] and row["native"])
    )
    row.update(
        base_alg=cfg[0],
        base_k=cfg[1],
        alg=ident[0],
        k=ident[1],
        reverse_native=reverse["native"],
        inner=False,
    )
    if row["native"]:
        paired = confirm(c, cfg, y, {s: (ident, z)}, m)[s]
        row.update(paired, inner=paired["accepted"])
    return row, y, z, base


def test_controls():
    rows = []
    repeated = []
    for number, case in enumerate(["regroup", "loss", "null"]):
        raw, truth = generate(number)
        for fixed in [False, True] if number == 0 else [False]:
            row, y, z, _ = evaluate_one(raw, fixed)
            if truth is not None:
                rare = set(np.flatnonzero(truth == 2))

                def rare_jaccard(lab):
                    return max(
                        len(g & rare) / len(g | rare)
                        for g in [set(np.flatnonzero(lab == h)) for h in np.unique(lab)]
                    )

                row.update(
                    ari_full_truth=old.overlap(y, truth)[0],
                    ari_reduced_truth=old.overlap(z, truth)[0],
                    rare_full=rare_jaccard(y),
                    rare_reduced=rare_jaccard(z),
                )
            row.update(case=case, mode="fixed_contrast" if fixed else "adaptive")
            if row["inner"] and not fixed:
                for model in ["hyper", "multi"]:
                    for j in range(16):
                        counts, perm = old.canonical(raw)
                        x = old.draw(
                            counts,
                            8121000
                            + (301 + number) * 1000
                            + j
                            + 100000 * (model == "multi"),
                            model,
                        )[:, np.argsort(perm)]
                        r, base_z, new_z, base = evaluate_one(x, False)
                        reduced = r["inner"]
                        ar, peer, _ = chance(z, new_z if reduced else base_z, 91000 + j)
                        ab, pb, _ = chance(y, base_z, 91000 + j)
                        obs = dict(
                            case=case,
                            model=model,
                            rep=j,
                            reduced=reduced,
                            ARI=ar,
                            delta_ARI=ar - ab,
                            delta_J=peer.mean() - pb.mean(),
                            gain_Q=r["gain_Q"] if reduced else 0.0,
                            gain_C=r["gain_C"] if reduced else 0.0,
                        )
                        for k, field in [
                            ("q", "q"),
                            ("sil", "sil"),
                            ("c10", "c10"),
                            ("worst", "worst_q"),
                            ("bigq", "bigq"),
                        ]:
                            v = base["g"][k]
                            val = r[field] if reduced else v
                            obs["slack_" + k] = (
                                val - v + 0.02
                                if k in ("sil", "c10")
                                else min(old.v.eps(v), old.v.eps(val)) - (val - v)
                            )
                        repeated.append(obs)
                row["external"] = external_verdict(
                    pd.Series(dict(row, reduced=True)),
                    pd.DataFrame(repeated).query("case==@case"),
                )
            rows.append(row)
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(dest / "controls.csv", index=False)
    if repeated:
        pd.DataFrame(repeated).to_csv(dest / "synthetic_repeats.csv", index=False)


if __name__ == "__main__":
    test_controls()
