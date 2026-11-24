"""Conditional reference from random assignments preserving every observed group size."""

import sys
from pathlib import Path
import pandas as pd, numpy as np
from method import ROOT, v, seed, dist, fit, overlap, stage_a
from sklearn.metrics import adjusted_rand_score

rows = []
for key in ["04", "05", "07", "10"]:
    out = ROOT.parent / "v7" / "results" / key
    _, c, _, _ = v.read_data(Path(sys.argv[1]), key)
    y = pd.read_csv(out / "primary.csv").group.to_numpy()
    g = np.bincount(y).argmax()
    log = pd.read_csv(out / "nested_full.csv")
    for item in log.itertuples():
        model = item.model
        r = item.rep
        x = stage_a.draw(c, seed(v.P["seeds"]["outer"], model, r), model)
        z, _ = fit(dist(stage_a.shares(x)), (item.algorithm, item.k))
        ari, pj, gj = overlap(y, z)
        assert np.isclose(item.ari, ari)
        rng = np.random.default_rng(803901 + r)
        sims = []
        for b in range(256):
            a, p, j = overlap(y, rng.permutation(z))
            sims.append([a, j[g], np.nanmean(p)])
        sim = np.array(sims)
        minor = y != g
        rows.append(
            dict(
                key=key,
                model=model,
                rep=r,
                largest_share=1 - minor.mean(),
                actual_ARI=ari,
                null_ARI=sim[:, 0].mean(),
                actual_J=gj[g],
                null_J=sim[:, 1].mean(),
                null_J95=np.quantile(sim[:, 1], 0.95),
                actual_peer=np.nanmean(pj),
                null_peer=sim[:, 2].mean(),
                minority_n=int(minor.sum()),
                minority_ARI=adjusted_rand_score(y[minor], z[minor]),
            )
        )
pd.DataFrame(rows).to_csv(ROOT / "results" / "concentration_null.csv", index=False)
