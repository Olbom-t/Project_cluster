"""Resolution audit on the presidential development dataset, separate from transfer."""

import sys
import numpy as np
import pandas as pd
from resolution import (
    ROOT,
    P,
    old,
    stage_a,
    read_data,
    dist,
    fit,
    panels,
    overlap,
    peerweak,
    seed,
    search,
    write,
)


def run(tables):
    _, c, _, _ = read_data(tables, "12")
    out = ROOT / "results" / "12"
    tr, te = panels(len(c))
    panels_ = dict(tune=tr, control=te, whole=np.arange(len(c)))
    choices = []
    for label, indices in panels_.items():
        wins, z, halves = search(c[indices], "full", P["seeds"]["selection"], True)
        best = wins["balanced"]
        r = z[(z.algorithm == best[0]) & (z.k == best[1])].iloc[0].to_dict()
        choices.append(
            dict(
                part=label,
                n=len(indices),
                half1=str(halves[0]),
                half2=str(halves[1]),
                **r
            )
        )
    write(out, "resolution_by_sample", choices)
    rows = []
    for r in range(6):
        perm = np.random.default_rng(22340 + r).permutation(len(c))
        for n in [512, 1024, 1700]:
            ix = np.sort(perm[:n])
            ct = c[ix]
            F = dist(stage_a.shares(ct))
            cfg = [("medoids", 5), ("hierarchy", 20)]
            ref = {ident: fit(F, ident) for ident in cfg}
            for model in ["hyper", "multi"]:
                scores = {ident: [] for ident in cfg}
                for j in range(12):
                    pert = stage_a.shares(
                        stage_a.draw(ct, seed(3000000 + 100 * r, model, j), model)
                    )
                    D = dist(pert)
                    for ident in cfg:
                        z, _ = fit(D, ident)
                        scores[ident].append(overlap(ref[ident][0], z)[0])
                for ident in cfg:
                    y, md = ref[ident]
                    q, *_ = old.quality(F, y, md)
                    rows.append(
                        dict(
                            subsample=r,
                            n=n,
                            algorithm=ident[0],
                            k=ident[1],
                            model=model,
                            ari=np.mean(scores[ident]),
                            **q
                        )
                    )
    write(out, "size_diagnostic", rows)


if __name__ == "__main__":
    run(sys.argv[1])
