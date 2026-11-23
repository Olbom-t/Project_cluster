"""Prefix and independent-stream precision of the k decision at unchanged counts."""

import sys
import numpy as np
import pandas as pd
from model import (
    KEYS,
    MODELS,
    assess,
    distributions,
    draw,
    fits,
    old,
    path,
    read,
    save,
    select,
    shares,
)
from grid import ALT, OTHER


def run(tables, key):
    _, c, _, _ = read(tables, key)
    tr, te = old.split(len(c))
    ks = ALT if key == "01" else OTHER
    output = []
    for phase, ix in [("tune", tr), ("hold", te)]:
        ct = c[ix]
        F = old.dist(shares(ct))
        base = {(a, k): (y, assess(F, y, md)) for a, k, y, md in fits(F, ks)}
        for stream in range(2):
            buffers = {
                (ident, model): [[], np.zeros(len(ix)), np.zeros(len(ix))]
                for ident in base
                for model in MODELS
            }
            for rep in range(32):
                for model in MODELS:
                    q = shares(
                        draw(
                            ct,
                            840000
                            + 1000 * stream
                            + 10000 * (model == "multi")
                            + 100 * int(phase == "hold")
                            + rep,
                            model,
                        )
                    )
                    for a, k, z, _ in fits(old.dist(q), ks):
                        ident = (a, k)
                        ari, _, pj, _ = distributions(base[ident][0], z)
                        aris, sums, n = buffers[ident, model]
                        aris.append(ari)
                        sums += np.nan_to_num(pj)
                        n += np.isfinite(pj)
                if rep + 1 not in [4, 8, 16, 32]:
                    continue
                rows = []
                for ident, (y, stats) in base.items():
                    row = dict(algorithm=ident[0], k=ident[1], **stats)
                    for model in MODELS:
                        aris, sums, n = buffers[ident, model]
                        valid = n > 0
                        row[model] = np.mean(aris)
                        row["peerweak_" + model] = np.mean(sums[valid] / n[valid] < 0.5)
                    rows.append(row)
                winner, comp = select(pd.DataFrame(rows))
                output.append(
                    dict(
                        phase=phase,
                        stream=stream,
                        R=rep + 1,
                        algorithm=winner.algorithm,
                        k=int(winner.k),
                        compromise=comp,
                        hyper=winner.hyper,
                        multi=winner.multi,
                    )
                )
            save(path(key) / "precision.csv", output)
    print(key, flush=True)


if __name__ == "__main__":
    for key in KEYS:
        run(sys.argv[1], key)
