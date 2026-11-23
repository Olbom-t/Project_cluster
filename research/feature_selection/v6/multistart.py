"""Altai diagnostic: does reducing the medoid objective stabilize the partition?"""

import sys
from audit import random_fit
from model import (
    MODELS,
    assess,
    distributions,
    draw,
    np,
    old,
    path,
    peer_average,
    read,
    save,
    shares,
)


def alternatives(D, k):
    y, m = old.fit(D, k, "medoids")

    def objective(labels, centers):
        return D[np.arange(len(D)), centers[labels]].mean()

    best = (objective(y, m), y, m)
    for s in range(4):
        z, c = random_fit(D, k, 709104 + s)
        val = objective(z, c)
        if val < best[0] - 1e-12:
            best = (val, z, c)
    return {"single": (y, m), "best_of_five": best[1:]}


def run(tables):
    _, c, p, _ = read(tables, "01")
    _, test = old.split(len(c))
    out = path("01")
    result = []
    for stage, ix in [("hold", test), ("all", np.arange(len(c)))]:
        counts = c[ix]
        F = old.dist(p[ix])
        for k in [20, 32, 50]:
            base = alternatives(F, k)
            for model in MODELS:
                rows = {s: [] for s in base}
                for r in range(12):
                    q = shares(
                        draw(
                            counts,
                            740000
                            + 10000 * (model == "multi")
                            + 1000 * (stage == "all")
                            + r,
                            model,
                        )
                    )
                    for s, (z, m) in alternatives(old.dist(q), k).items():
                        rows[s].append(distributions(base[s][0], z))
                for s, vals in rows.items():
                    y, m = base[s]
                    js = peer_average(np.stack([v[2] for v in vals]))
                    result.append(
                        dict(
                            stage=stage,
                            k=k,
                            method=s,
                            model=model,
                            ari=np.mean([v[0] for v in vals]),
                            weak=np.mean(np.mean([v[1] for v in vals], axis=0) < 0.8),
                            peerweak=np.mean(js[np.isfinite(js)] < 0.5),
                            **assess(F, y, m)
                        )
                    )
            save(out / "multistart.csv", result)


if __name__ == "__main__":
    run(sys.argv[1])
