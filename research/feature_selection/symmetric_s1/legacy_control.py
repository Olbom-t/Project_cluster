"""Diagnostic comparison of old and symmetric individual rules on the same saved settings."""

import pandas as pd
from controls import generate
from symmetric_rule import HERE, old, ext
from outcomes import witness


def run():
    rows = []
    controls = pd.read_csv(HERE / "results/controls.csv", keep_default_na=False)
    for r in controls.itertuples():
        number = ["regroup", "loss", "null"].index(r.case)
        raw, _ = generate(number)
        c, order = old.canonical(raw)
        F = old.exact_matrix(c, old.atom(4))
        W = old.exact_matrix(c, old.backmap((1, 2, 12), order))
        y = old.fit(F, (r.base_alg, r.base_k))[0]
        z = old.fit(W, (r.alg, r.k))[0]
        margin = ext.margins(F, y)
        n, rest = ext.assignments(F, W, y, z, margin)
        a, b = witness(F, W, y, margin > 0.02 + 1e-12)
        rows.append(
            dict(
                case=r.case,
                mode=r.mode,
                cm12_unrestored=n - len(rest),
                cm12_pair_veto=a >= 0,
                s1_local_bad=r.local_bad,
                s1_pair_veto=r.pairs > 0,
            )
        )
    pd.DataFrame(rows).to_csv(HERE / "results/legacy_control.csv", index=False)


if __name__ == "__main__":
    run()
