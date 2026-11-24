"""Mechanistic sensitivity: preserve a known deterministic split in outer draws only."""

import numpy as np
import pandas as pd
from method import ROOT, MODELS, seed, stage_a, selection, select_features
from synthetic import generate

rows = []
for rep in range(3):
    c, _ = generate(2, rep)
    for m in MODELS:
        for r in range(3):
            for coupled in [False, True]:
                x = c
                if coupled:
                    x = np.column_stack([x[:, :2], x[:, 2:].sum(1)])
                x = stage_a.draw(x, seed(9490000, m, r), m)
                if coupled:
                    last = x[:, -1]
                    x = np.column_stack([x[:, :2], last // 2, last - last // 2])
                alg = selection(x, base=9500000 + r * 1000)
                s, cs, checks = select_features(x, alg, base=9600000 + r * 20000)
                for phase, row in zip(["hold", "whole"], checks):
                    rows.append(
                        dict(
                            rep=rep,
                            model=m,
                            draw=r,
                            coupled=coupled,
                            candidate=cs.iloc[0].spec,
                            chosen=s,
                            phase=phase,
                            **row,
                        )
                    )
pd.DataFrame(rows).to_csv(ROOT / "results" / "split_diagnostic.csv", index=False)
