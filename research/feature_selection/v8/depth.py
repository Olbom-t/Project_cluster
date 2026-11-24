import pandas as pd, numpy as np
from method import (
    ROOT,
    MODELS,
    seed,
    stage_a,
    selection,
    select_features,
    assess,
    fit,
    dist,
    overlap,
)
from sklearn.metrics import adjusted_rand_score

rows = []
for rep in range(3):
    rng = np.random.default_rng(89100 + rep)
    y = np.resize(np.arange(3), 180)
    rng.shuffle(y)
    u = rng.beta(0.4, 0.4, len(y))
    p = np.column_stack([0.27 + 0.09 * np.eye(3)[y], 0.10 * u, 0.10 * (1 - u)])
    size = rng.uniform(1, 2, len(y))
    signal = np.var([p[y == i, :3].mean(0) for i in range(3)], axis=0).mean()
    for depth in [25, 100, 1000]:
        N = np.rint(size * depth).astype(int)
        gen = np.random.default_rng(89400 + 10000 * rep + depth)
        c = np.stack([gen.multinomial(t, r) for t, r in zip(N, p)])
        ident = selection(c)
        s, cs, checks = select_features(c, ident)
        z, q, _ = assess(c, s, ident)
        vals = {}
        for m in MODELS:
            ar = []
            for j in range(12):
                x = stage_a.draw(c, seed(89900, m, j), m)
                zz, _ = fit(dist(stage_a.shares(x), s), ident)
                ar.append(overlap(z, zz)[0])
            vals[m] = np.mean(ar)
        rows.append(
            dict(
                rep=rep,
                depth=depth,
                noise_to_signal=np.mean(p[:, :3] * (1 - p[:, :3]) / N[:, None])
                / signal,
                spec=s,
                k=ident[1],
                truth_ARI=adjusted_rand_score(y, z),
                q95=q["q95"],
                **vals,
            )
        )
pd.DataFrame(rows).to_csv(ROOT / "results" / "depth.csv", index=False)
