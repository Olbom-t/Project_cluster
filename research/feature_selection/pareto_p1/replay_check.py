"""Supplementary robustness check on the same structured synthetic population."""

import pandas as pd
import numpy as np
from controls_p1 import sample, assess
from rule import HERE
from symmetric_rule import old


def run():
    raw, truth = sample(False)
    c, order = old.canonical(raw)
    out = []
    for model in ["hyper", "multi"]:
        for j in range(16):
            seed = 3621000 + j + 100000 * (model == "multi")
            x = old.draw(c, seed, model)[:, np.argsort(order)]
            for row in assess(x, truth, False):
                out.append(
                    dict(
                        model=model,
                        rep=j,
                        seed=seed,
                        **{
                            k: row[k]
                            for k in [
                                "mode",
                                "native",
                                "failed",
                                "harmed",
                                "maximum",
                                "concentration",
                                "truth_before",
                                "truth_after",
                            ]
                        },
                    )
                )
    pd.DataFrame(out).to_csv(HERE / "results/control_repeats.csv", index=False)


if __name__ == "__main__":
    run()
