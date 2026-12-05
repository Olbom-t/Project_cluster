"""Rebuild the frozen, data-dependent nomination bank inside each held-out draw."""

import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from intake import HERE

sys.path.insert(0, str(HERE.parent / "dimensional_selection"))
from dimension_fit import old, nominate
from utility import measure_operations


def run(i):
    dst = HERE / "results" / str(i)
    while not (dst / "outcome.json").exists():
        time.sleep(2)
    f = pd.read_csv(HERE / "normalized" / f"{i}.csv")
    names = list(f.columns[2:])
    x = f.iloc[:, 2:].to_numpy()
    c, p = old.canonical(x, names)
    results = pd.read_csv(dst / "by_dimension.csv", dtype={"mask": str})
    native = pd.read_csv(dst / "candidates.csv", dtype={"mask": str})
    config = native[native["mask"] == "FULL"].iloc[0]
    assert set(nominate(x, measure_operations(x, (config.alg, int(config.k))))) == set(
        native["mask"]
    ) - {"FULL"}
    draws = pd.read_csv(dst / "replays.csv").query("mask=='FULL' and rep>=4")
    out = []
    for row in draws.itertuples():
        x1 = old.draw(
            c, 8121000 + i * 1000 + row.rep + 100000 * (row.model == "multi"), row.model
        )[:, np.argsort(p)]
        bank = nominate(x1, measure_operations(x1, (row.alg, int(row.k))))
        for w in results[results["mask"] != "FULL"].itertuples():
            methods = bank.get(w.mask, [])
            out.append(
                dict(
                    id=i,
                    model=row.model,
                    rep=row.rep,
                    dim=w.dim,
                    mask=w.mask,
                    nominated=bool(methods),
                    methods="|".join(methods),
                    original_method=bool(set(methods) & set(w.methods.split("|"))),
                )
            )
    pd.DataFrame(out).to_csv(dst / "rediscovery.csv", index=False)
    print(i, "rediscovery complete", flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, [int(a) for a in sys.argv[1:]] or (21, 23, 22, 24)))
