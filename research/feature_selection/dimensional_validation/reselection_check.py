"""Audit the mandatory 90% gate for a native-positive case reaching the outer tests."""

import numpy as np
import pandas as pd
from native_evidence import (
    HERE,
    old,
    StrictInput,
    evaluate,
    key,
    setting,
    nominate,
    measure_operations,
)


def inspect(i):
    path = HERE / "results" / str(i)
    if not pd.read_csv(path / "strict_native.csv").accepted.any():
        return
    f = pd.read_csv(HERE / "normalized" / f"{i}.csv")
    names = list(f.columns[2:])
    raw = f.iloc[:, 2:].to_numpy()
    c, p = old.canonical(raw, names)
    cfg = key(setting(evaluate(c)[0])[0])
    records = []
    for model in ["hyper", "multi"]:
        failures = 0
        for rep in range(16):
            seed = 8121000 + i * 1000 + 100000 * (model == "multi") + rep
            x = old.draw(c, seed, model)[:, np.argsort(p)]
            canon, _ = old.canonical(x, names)
            cfg1 = key(setting(evaluate(canon)[0])[0])
            extras = nominate(x, measure_operations(x, cfg1))
            mask, _ = StrictInput(x, names, extras, cfg).pick()
            records.append(dict(model=model, rep=rep, seed=seed, mask=mask or "FULL"))
            failures += mask is None
            if failures >= 2:
                break
            pd.DataFrame(records).to_csv(
                path / "strict_reselection_witness.csv", index=False
            )
    pd.DataFrame(records).to_csv(path / "strict_reselection_witness.csv", index=False)


if __name__ == "__main__":
    inspect(22)
