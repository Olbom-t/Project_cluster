"""Fresh outer counts and independent inner H/M memberships, with archive checks."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys, time
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0, str(AREA / "typology_final"))
from study import IDS, load, real_dir, old, chance, quality, details
from structure12 import evaluate_outer, setting, key

OUT = HERE / "results"


def outer_seed(i, model, j):
    return 962070000 + 1000 * i + 100000 * (model == "multi") + j


def build_ensemble(x, names, cfg, seeds):
    canon, _ = old.canonical(x, names)
    labels = []
    for h, model in enumerate(("hyper", "multi")):
        for seed in seeds[h]:
            a = old.draw(canon, int(seed), model)
            F = old.exact_matrix(a, old.atom(a.shape[1]))
            labels.append(old.fit(F, cfg)[0])
    return np.array(labels, dtype=np.int16)


def data_draw(x, names, seed, model):
    c, o = old.canonical(x, names)
    return old.draw(c, seed, model)[:, np.argsort(o)]


def make(i):
    if i not in IDS:
        raise ValueError("Development IDs only")
    start = time.monotonic()
    f, x, names, *_ = load(i)
    p = OUT / str(i) / "ensemble"
    p.mkdir(exist_ok=True, parents=True)
    ref = (
        pd.read_csv(real_dir(i) / f"decisions/{i:02}.csv")
        .query("mode=='default'")
        .iloc[0]
    )
    cfg = ref.alg, int(ref.k)
    y = pd.read_csv(real_dir(i) / f"labels/{i:02}.csv").full.to_numpy() - 1
    if not (p / "native.npz").exists():
        seeds = np.array(
            [[8121000 + i * 1000 + b + h * 100000 for b in range(4)] for h in range(2)]
        )
        members = build_ensemble(x, names, cfg, seeds)
        for h, m in enumerate(("hyper", "multi")):
            for b in range(4):
                ar, jacc, _ = chance(y, members[4 * h + b], 91000 + b)
                a = (
                    pd.read_csv(real_dir(i) / f"outer/{i:02}_{m}_{b:02}.csv")
                    .query("mode=='fixed'")
                    .iloc[0]
                )
                np.testing.assert_allclose(ar, a.ari, atol=1e-12)
                with np.load(real_dir(i) / f"peers/{i:02}_{m}_{b:02}.npz") as prev:
                    np.testing.assert_allclose(jacc, prev["fixed"], atol=1e-6)
        save(
            p / "native.npz",
            y=y,
            members=members,
            seeds=seeds,
            alg=cfg[0],
            k=cfg[1],
            source_line=f.source_line,
        )
    for h, m in enumerate(("hyper", "multi")):
        for j in range(4, 16):
            path = p / f"{m}_{j}.npz"
            if path.exists():
                continue
            seed = outer_seed(i, m, j)
            a = data_draw(x, names, seed, m)
            c, _ = old.canonical(a, names)
            grid, labs = evaluate_outer(c, cfg)
            ident = key(setting(grid)[0])
            z = labs[ident]
            seeds = np.array(
                [
                    [
                        1300000000 + 1000000 * i + 10000 * h + 100 * j + 10 * v + b
                        for b in range(4)
                    ]
                    for v in range(2)
                ]
            )
            members = build_ensemble(a, names, ident, seeds)
            save(
                path,
                y=z,
                members=members,
                seeds=seeds,
                outer=seed,
                alg=ident[0],
                k=ident[1],
            )
    print(i, round(time.monotonic() - start), flush=True)


def save(path, **values):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **values)
    temp.replace(path)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(
            pool.map(
                make,
                [int(s) for s in sys.argv[1:]] or (7, 5, 3, 14, 17, 6, 2, 19, 16, 10),
            )
        )
