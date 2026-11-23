"""Evaluate the two alternative resolution requirements at fixed discovery choices."""

import argparse

import pandas as pd
import numpy as np
from sklearn.metrics import adjusted_rand_score
from engine import (
    FILES,
    ROOT,
    PROTOCOL,
    dist,
    fit,
    noise,
    quality,
    read_file,
    repeat_counts,
    save,
    split,
)


def pick(out, compression):
    grid = pd.read_csv(out / "grid.csv")
    draws = pd.read_csv(out / "grid_repeats.csv").pivot(
        index="rep", columns=["algorithm", "k"], values="ari"
    )
    qualified = grid[
        (grid.compression <= compression)
        & ~grid.giant
        & (grid.tiny <= 0.05)
        & (grid.sil > 0)
    ]
    if qualified.empty:
        qualified = grid
    best = qualified.loc[qualified.ari.idxmax()]
    candidates = []
    for row in qualified.itertuples():
        diff = draws[best.algorithm, best.k] - draws[row.algorithm, row.k]
        if diff.mean() <= diff.sem() + 1e-12:
            candidates.append(row)
    return min(candidates, key=lambda row: (row.k, -row.sil, row.algorithm))


def run_file(path, out):
    _, counts, _, _ = read_file(path)
    _, held = split(len(counts))
    rows = []
    for target in [
        PROTOCOL["primary_compression"],
        *PROTOCOL["secondary_compressions"],
    ]:
        row = pick(out, target)
        for stage, c in [("hold", counts[held]), ("all", counts)]:
            p = c / c.sum(1)[:, None]
            F = dist(p)
            y, med = fit(F, row.k, row.algorithm)
            q, groups, *_ = quality(F, y, med)
            joint = {}
            for model, runs in repeat_counts(stage):
                aris = []
                for rep in range(runs):
                    seed = (
                        (11000 if stage == "hold" else 21000)
                        + (1000 if model == "multi" else 0)
                        + rep
                    )
                    pp, _ = noise(c, seed, model)
                    z, _ = fit(dist(pp), row.k, row.algorithm)
                    aris.append(adjusted_rand_score(y, z))
                joint[model] = np.mean(aris)
            rows.append(
                dict(
                    target=target,
                    stage=stage,
                    algorithm=row.algorithm,
                    k=row.k,
                    min_n=min(g["n"] for g in groups),
                    max_n=max(g["n"] for g in groups),
                    **joint,
                    **q
                )
            )
    save(out / "sensitivity.csv", rows)


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser()
    parser.add_argument("tables", type=Path)
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    for key in args.keys:
        run_file(args.tables / FILES[key], ROOT / "results" / key)
