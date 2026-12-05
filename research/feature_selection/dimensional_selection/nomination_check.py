"""Supplementary test of rediscovery for the Moscow simple and joint-utility cases."""

from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import numpy as np
import pandas as pd
from dimension_fit import HERE, OUT, load, old, nominate, local_scores
from fast_tv import compact_geometry


def check(job):
    i, model, j = job
    _, raw, names, _, _ = load(i)
    c, order = old.canonical(raw, names)
    x = old.draw(c, 8121000 + i * 1000 + j + 100000 * (model == "multi"), model)[
        :, np.argsort(order)
    ]
    draw = pd.read_csv(OUT / str(i) / f"{model}_{j:02}.csv")
    base = draw[draw["mask"] == "FULL"].iloc[0]
    cfg = (base.alg, int(base.k))
    p = x / x.sum(1, keepdims=True)
    if i == 5:
        r = 3
        top = np.argsort(-p.var(0), kind="stable")[:r]
        mask = old.name(tuple(sorted(1 << int(t) for t in top)))
        method = "variance"
    else:
        r = 9
        method = "joint_utility"
        d = len(names)
        bits = old.atom(d)
        F = old.exact_matrix(x, bits)
        singles = []
        for h in range(d):
            s = tuple(b for b in bits if b != 1 << h)
            y = old.fit(old.exact_matrix(x, s), cfg)[0]
            g = compact_geometry(F, y)
            sil = local_scores(F, y)[0]
            singles.append(
                dict(
                    s=old.name(s),
                    operation="omit_one",
                    delta_Q=g["q"] - base.q,
                    delta_C=g["c10"] - base.c10,
                    delta_sil=sil - base.sil,
                )
            )
        effects = list(singles)
        for a, b in combinations(np.argsort(p.mean(0), kind="stable")[:4], 2):
            s = tuple(v for v in bits if v not in (1 << int(a), 1 << int(b)))
            y = old.fit(old.exact_matrix(x, s), cfg)[0]
            q = compact_geometry(F, y)["q"]
            effects.append(
                dict(
                    s=old.name(s),
                    operation="omit_pair",
                    interaction_delta_Q=q
                    - base.q
                    - singles[a]["delta_Q"]
                    - singles[b]["delta_Q"],
                )
            )
        bank = nominate(x, pd.DataFrame(effects))
        masks = [
            m for m, tags in bank.items() if method in tags and len(old.spec(m)) == r
        ]
        mask = masks[0] if masks else ""
    orig = (
        pd.read_csv(HERE / "summaries" / str(i) / "by_dimension.csv")
        .query("id==@i and dim==@r")
        .iloc[0]["mask"]
    )
    return dict(
        id=i,
        dim=r,
        model=model,
        rep=j,
        method=method,
        selected_mask=mask,
        reference=orig,
        exact=(mask == orig),
    )


if __name__ == "__main__":
    jobs = [(i, m, j) for i in [5, 7] for m in ["hyper", "multi"] for j in range(4, 16)]
    with ProcessPoolExecutor(2) as pool:
        frame = pd.DataFrame(pool.map(check, jobs))
    frame.to_csv(HERE / "renomination.csv", index=False)
    print(frame.groupby(["id", "model"]).exact.sum())
