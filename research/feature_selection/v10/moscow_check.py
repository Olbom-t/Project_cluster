"""Independent whole-file check of the single retrospective Moscow Oblast candidate."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from experiments import OUT, data, spec, project, fit, stage_a, dist, overlap, v
from select10 import rowkey


def run():
    _, counts, _ = data("07")
    folder = OUT / "real" / "07"
    gates = pd.read_csv(folder / "gates.csv", dtype={"spec": str})
    candidates = gates[(gates["mode"] == "adaptive") & (gates.spec == "5844.10539")]
    base = pd.read_csv(folder / "summary.csv", dtype={"spec": str})
    base = base[base["mode"] == "full"].iloc[0]
    specs = [
        (spec(record.spec), record.alg, int(record.k))
        for record in (base, candidates.iloc[0])
    ]

    def labels(p):
        return [fit(dist(project(p, s)), (alg, k))[0] for s, alg, k in specs]

    reference = labels(stage_a.shares(counts))
    rows = []
    for h, model in enumerate(v.MODELS):
        for i in range(32):
            seed = 322700000 + h * 10000 + i
            draw = labels(stage_a.shares(stage_a.draw(counts, seed, model)))
            metrics = []
            for orig, repeat in zip(reference, draw):
                ari, peer, _ = overlap(orig, repeat)
                aligned, _ = v.old.align(orig, repeat)
                metrics.append(
                    np.array([ari, np.nan_to_num(peer).mean(), aligned.mean()])
                )
            a, b = metrics
            rows.append(
                dict(
                    model=model,
                    rep=i,
                    seed=seed,
                    base_ari=a[0],
                    reduced_ari=b[0],
                    delta_ari=b[0] - a[0],
                    delta_peer=b[1] - a[1],
                    delta_aligned=b[2] - a[2],
                )
            )
    out = OUT / "moscow"
    out.mkdir(exist_ok=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / "pairs.csv", index=False)
    stats = []
    for model, g in d.groupby("model"):
        for metric in ("delta_ari", "delta_peer", "delta_aligned"):
            v0 = g[metric]
            se = v0.std(ddof=1) / np.sqrt(len(v0))
            stats.append(
                dict(
                    model=model,
                    metric=metric,
                    mean=v0.mean(),
                    lower=v0.mean() - t.ppf(0.95, 31) * se,
                    upper=v0.mean() + t.ppf(0.95, 31) * se,
                    full_ari=g.base_ari.mean(),
                    reduced_ari=g.reduced_ari.mean(),
                )
            )
    pd.DataFrame(stats).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    run()
