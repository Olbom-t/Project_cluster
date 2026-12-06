"""Diagnostic comparison with the control's reselected k on the very same counts."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from study import OUT, IDS, load, old, quality, chance, branches, fields
from assessment import assess


def run(i):
    f, x, names, *_ = load(i)
    p = OUT / str(i)
    n = pd.read_csv(p / "native.csv").query("arm=='control'").copy()
    r = pd.read_csv(p / "replays.csv").query("arm=='control'").copy()
    full = old.atom(x.shape[1])
    tree = branches(x, fixed_k=int(n.iloc[0].k))["joint"]
    native = dict(
        arm="matched_control",
        **fields(tree),
        **quality(old.exact_matrix(x, full), tree.y),
    )
    rows = []
    c, order = old.canonical(x, names)
    for row in r.itertuples():
        a = old.draw(
            c, 8121000 + i * 1000 + row.rep + 100000 * (row.model == "multi"), row.model
        )[:, np.argsort(order)]
        m = branches(a, fixed_k=int(row.k))["joint"]
        ari, peer, _ = chance(tree.y, m.y, 91000 + row.rep)
        rows.append(
            dict(
                arm="matched_control",
                model=row.model,
                rep=row.rep,
                control_k=row.k,
                **fields(m),
                **quality(old.exact_matrix(a, full), m.y),
                ari=ari,
                weak=(peer < 0.5).mean(),
                J=peer.mean(),
            )
        )
    nat = pd.concat([n, pd.DataFrame([native])], ignore_index=True)
    rep = pd.concat([r, pd.DataFrame(rows)], ignore_index=True)
    gate, intervals = assess(nat.set_index("arm"), rep, "matched_control", "control")
    pd.DataFrame(
        [
            dict(
                **native,
                control_k=n.iloc[0].k,
                NI=gate["NI"],
                passes=gate["passes"],
                gain_targets=gate["gain_targets"],
                failures=gate["model_failures"],
            )
        ]
    ).to_csv(p / "equal_k_native.csv", index=False)
    pd.DataFrame(rows).to_csv(p / "equal_k_replays.csv", index=False)
    pd.DataFrame(intervals).to_csv(p / "equal_k_intervals.csv", index=False)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, IDS))
