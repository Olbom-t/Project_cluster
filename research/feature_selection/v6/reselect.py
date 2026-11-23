"""Nested retuning of the complete full-feature resolution grid on held precincts."""

import sys
import numpy as np
import pandas as pd
from grid import evaluate, ALT, OTHER
from model import (
    KEYS,
    MODELS,
    adjusted_rand_score,
    draw,
    front,
    old,
    path,
    read,
    save,
    select,
    shares,
)


def solution(c, ks, seed):
    g = evaluate(c, "full", ks, seed, 4)
    w, comp = select(g)
    D = old.dist(shares(c))
    y, md = old.fit(D, int(w.k), w.algorithm)
    return y, w.algorithm, int(w.k), bool(comp)


def run(tables, key):
    _, c, _, _ = read(tables, key)
    out = path(key)
    if key == "01":
        g = evaluate(c, "full", ALT, 510000, 12)
        g["pareto"] = front(
            g,
            dict(
                own=1,
                q95=1,
                largest=1,
                sil=-1,
                hyper=-1,
                multi=-1,
                peerweak_multi=1,
                k=1,
            ),
        )
        save(out / "altai_whole_grid.csv", g)
    _, te = old.split(len(c))
    c = c[te]
    ks = ALT if key == "01" else OTHER
    y, alg, k, comp = solution(c, ks, 320000)
    rows = []
    for model in ["unchanged", *MODELS]:
        for rep in range(4 if model == "unchanged" else 8):
            z = (
                c
                if model == "unchanged"
                else draw(c, 360000 + 10000 * (model == "multi") + rep, model)
            )
            D = old.dist(shares(z))
            fixed, _ = old.fit(D, k, alg)
            other, a, newk, fallback = solution(
                z,
                ks,
                400000
                + 40 * rep
                + 1200 * (model == "multi")
                + 2400 * (model == "unchanged"),
            )
            rows.append(
                dict(
                    model=model,
                    rep=rep,
                    base_algorithm=alg,
                    base_k=k,
                    base_compromise=comp,
                    algorithm=a,
                    k=newk,
                    compromise=fallback,
                    ari_fixed=adjusted_rand_score(y, fixed),
                    ari_reselect=adjusted_rand_score(y, other),
                    same_draw_ari=adjusted_rand_score(fixed, other),
                )
            )
        save(out / "reselect.csv", rows)
    print(key, flush=True)


if __name__ == "__main__":
    for key in sys.argv[2:] or KEYS:
        run(sys.argv[1], key)
