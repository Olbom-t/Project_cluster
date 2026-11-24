import sys, time
import pandas as pd
import numpy as np
from search import ROOT, v, project, fit, dist, name, atom, stage_a, screen
from method import selection
from pilot import tables


def describe(key):
    folder = ROOT / "results" / key
    _, c, p, names = v.read_data(tables, key)
    full = dist(p)
    d = c.shape[1]
    h = np.maximum(1, np.rint(0.95 * c.sum(1)))
    rows = []
    tr = v.panels(len(c))[0]
    if len(tr) > 144:
        tr = np.sort(np.random.default_rng(71838).choice(tr, 144, replace=False))
    ident = selection(c, base=441000, reps=8, grid=[3, 5, 8, 12])
    _, _, proxy = screen(c[tr], ident)
    for r in pd.read_csv(folder / "metrics.csv", dtype={"s": str}).itertuples():
        s = tuple(map(int, r.s.split(".")))
        start = time.perf_counter()
        x = project(p, s)
        D = dist(x)
        z, md = fit(D, (r.alg, r.k))
        q, g, _, _, _ = v.old.quality(full, z, md)
        elapsed = time.perf_counter() - start
        eigen = np.linalg.eigvalsh(np.atleast_2d(np.cov(x, rowvar=False)))
        mv = x * (1 - x) / h[:, None]
        rows.append(
            dict(
                s=r.s,
                alg=r.alg,
                k=r.k,
                fit_quality_seconds=elapsed,
                affine_rank=np.linalg.matrix_rank(x - x.mean(0)),
                participation_rank=eigen.sum() ** 2 / max((eigen**2).sum(), 1e-25),
                required_counts=sum(b.bit_count() for b in s),
                noise_H=np.mean(
                    (
                        mv
                        * (c.sum(1) - h)[:, None]
                        / np.maximum(1, c.sum(1) - 1)[:, None]
                    ).sum(1)
                ),
                noise_M=mv.sum(1).mean(),
                median=q["median"],
                q90=q["q90"],
                large_n=max(gg["n"] for gg in g),
                covered_15=sum(gg["n"] for gg in g if gg["q95"] <= 0.15) / len(c),
                L1_proxy_loss=proxy[s][0],
                L1_anchor_error=proxy[s][1],
                L1_risk=proxy[s][2],
                L1_retained_info=-proxy[s][3],
            )
        )
    pd.DataFrame(rows).to_csv(folder / "cost.csv", index=False)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        describe(k)
        print(k, flush=True)
