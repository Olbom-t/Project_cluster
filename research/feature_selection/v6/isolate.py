"""Compositional interventions and a multinomial covariance-matched control."""

import json, sys
import numpy as np
import pandas as pd
from model import (
    KEYS,
    MODELS,
    adjusted_rand_score,
    draw,
    fits,
    old,
    path,
    read,
    save,
    shares,
)


def intervention(p, q, j):
    mass = 1 - p[:, j]
    newmass = 1 - q[:, j]
    # A zero denominator may occur for small precincts. Record fallback explicitly.
    only = p * np.divide(newmass, mass, out=np.ones(len(p)), where=mass > 0)[:, None]
    only[:, j] = q[:, j]
    rest = q * np.divide(mass, newmass, out=np.ones(len(p)), where=newmass > 0)[:, None]
    missing = (newmass <= 0) & (mass > 0)
    rest[missing] = p[missing]
    rest[:, j] = p[:, j]
    return only, rest, missing


def variance_matched(c, seed):
    rng = np.random.default_rng(seed)
    n = c.sum(1)
    h = np.maximum(1, np.rint(0.95 * n).astype(int))
    p = shares(c)
    q = p.copy()
    for i in np.flatnonzero(h < n):
        size = round(float(h[i]) * (n[i] - 1) / (n[i] - h[i]))
        q[i] = rng.multinomial(size, p[i]) / size
    return q


def run(tables, key):
    out = path(key)
    _, c, p, names = read(tables, key)
    _, te = old.split(len(c))
    c = c[te]
    p = p[te]
    k = json.loads((old.ROOT / "results" / key / "locked.json").read_text())["k"]
    base = {a: y for a, _, y, _ in fits(old.dist(p), [k])}
    rows = []
    equiv = []
    for model in MODELS:
        for r in range(16):
            q = shares(draw(c, 612000 + r + 10000 * (model == "multi"), model))
            ari_all = {
                a: adjusted_rand_score(base[a], z)
                for a, _, z, _ in fits(old.dist(q), [k])
            }
            for a, v in ari_all.items():
                equiv.append(dict(algorithm=a, model=model, rep=r, ari=v))
            for j in range(p.shape[1]):
                only, rest, missing = intervention(p, q, j)
                scores = {}
                for mode, x in [("only", only), ("rest", rest)]:
                    assert np.allclose(x.sum(1), 1) and x.min() >= -1e-12
                    scores[mode] = {
                        a: adjusted_rand_score(base[a], z)
                        for a, _, z, _ in fits(old.dist(x), [k])
                    }
                for a in base:
                    rows.append(
                        dict(
                            j=j + 1,
                            name=names[j],
                            rep=r,
                            model=model,
                            algorithm=a,
                            ari_all=ari_all[a],
                            ari_only=scores["only"][a],
                            ari_rest=scores["rest"][a],
                            restore=scores["rest"][a] - ari_all[a],
                            absolute_move=np.abs(q[:, j] - p[:, j]).mean(),
                            fallback=int(missing.sum()),
                        )
                    )
    for r in range(16):
        q = variance_matched(c, 634000 + r)
        for a, _, z, _ in fits(old.dist(q), [k]):
            equiv.append(
                dict(
                    algorithm=a,
                    model="multi_variance_matched",
                    rep=r,
                    ari=adjusted_rand_score(base[a], z),
                )
            )
    save(out / "isolated_draws.csv", rows)
    save(out / "equal_variance.csv", equiv)
    print(key, flush=True)


if __name__ == "__main__":
    for k in KEYS:
        run(sys.argv[1], k)
