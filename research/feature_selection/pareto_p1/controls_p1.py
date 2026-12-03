"""Fresh adaptive controls and prescribed partition contrasts, before the real archive."""

import numpy as np
import pandas as pd
from rule import HERE, P1Space
from symmetric_rule import old
from structure12 import evaluate, key, setting
from solver import family_size
from near_search import confirm


def sample(null):
    rng = np.random.default_rng(202612037 + int(null))
    truth = np.repeat(np.arange(6), [45, 45, 45, 45, 5, 1])
    truth = np.r_[truth, 2]
    x = np.r_[
        np.repeat([0.16, 0.32, 0.65, 0.79, 0.48, 0.96], [45, 45, 45, 45, 5, 1]), 0.71
    ]
    p = np.column_stack([x, 0.3 * (1 - x), 0.4 * (1 - x), 0.3 * (1 - x)])
    if null:
        p = rng.dirichlet(60 * np.array([0.34, 0.30, 0.20, 0.16]), size=len(x))
    return np.array(
        [rng.multinomial(6000 if null else 1000000, row) for row in p]
    ), truth


def relabel(z):
    return np.unique(z, return_inverse=True)[1]


def assess(raw, truth, null):
    rows = []
    c, order = old.canonical(raw)
    s = old.backmap((1, 2, 12), order)
    F = old.exact_matrix(c, old.atom(4))
    W = old.exact_matrix(c, s)
    sp = P1Space(F, family_size(4))

    def fit(spec):
        grid, labels = evaluate(c, spec)
        k = key(setting(grid)[0])
        return k, labels[k]

    cfg, y = fit(old.atom(4))
    ident, z = fit(s)
    cases = {"adaptive": (y, z)}
    if not null:
        y = truth.copy()
        y[y == 1] = 0
        z = truth.copy()
        z[-1] = 3
        for name in ["moderate", "severe", "rare", "isolated"]:
            w = z.copy()
            if name == "severe":
                w[-1] = 0
            if name == "rare":
                w[w == 4] = 1
            if name == "isolated":
                w[w == 5] = 3
            cases[name] = (relabel(y), relabel(w))
    for mode, (y, z) in cases.items():
        r = sp.compare(sp.describe(W, z), sp.describe(F, y))
        r.update(
            control="unimodal" if null else "structured",
            mode=mode,
            truth_before=old.overlap(y, truth)[0] if not null else None,
            truth_after=old.overlap(z, truth)[0] if not null else None,
            k_full=len(set(y)),
            k_reduced=len(set(z)),
        )
        if mode == "adaptive" and r["native"]:
            r.update(confirm(c, cfg, y, {s: (ident, z)}, family_size(4))[s])
        rows.append(r)
    return rows


def run():
    rows = []
    for null in [False, True]:
        rows.extend(assess(*sample(null), null))
    (HERE / "results").mkdir(exist_ok=True)
    pd.DataFrame(rows).drop(columns=["parts", "ref_parts", "group_counts"]).to_csv(
        HERE / "results/controls.csv", index=False
    )


if __name__ == "__main__":
    run()
