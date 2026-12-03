"""Supplementary paired replay of the positive control. Never changes the frozen verdict."""

import numpy as np
import pandas as pd
from controls import generate, evaluate_one
from symmetric_rule import HERE, old


def run():
    raw, truth = generate(0)
    c, order = old.canonical(raw)
    rows = []
    for model in ["hyper", "multi"]:
        for j in range(16):
            raw_draw = old.draw(
                c, 8121000 + 301000 + j + 100000 * (model == "multi"), model
            )[:, np.argsort(order)]
            for fixed in [False, True]:
                r, y, z, _ = evaluate_one(raw_draw, fixed)
                rows.append(
                    dict(
                        model=model,
                        rep=j,
                        mode="diagnostic_2_3" if fixed else "adaptive",
                        base_k=r["base_k"],
                        k=r["k"],
                        native=r["native"],
                        inner=r["inner"],
                        full_truth=old.overlap(truth, y)[0],
                        reduced_truth=old.overlap(truth, z)[0],
                        gain_Q=r["gain_Q"],
                        local_bad=r["local_bad"],
                    )
                )
    pd.DataFrame(rows).to_csv(
        HERE / "results/positive_control_replays.csv", index=False
    )


if __name__ == "__main__":
    run()
