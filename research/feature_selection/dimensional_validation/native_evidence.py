"""Recover the native CM gates for the presidential case reaching full reselection."""

import sys
import pandas as pd
from intake import HERE

sys.path.insert(0, str(HERE.parent / "dimensional_selection"))
from dimension_fit import old, evaluate, key, setting, nominate
from utility import measure_operations
from certification import StrictInput


def run(i):
    f = pd.read_csv(HERE / "normalized" / f"{i}.csv")
    names = list(f.columns[2:])
    raw = f.iloc[:, 2:].to_numpy()
    c, _ = old.canonical(raw, names)
    cfg = key(setting(evaluate(c)[0])[0])
    tested = nominate(raw, measure_operations(raw, cfg))
    dr = StrictInput(raw, names, tested)
    selected, _ = dr.pick()
    tab = pd.DataFrame(
        [dict(row, selected_native=(m == selected)) for m, row in dr.rows.items()]
    )
    tab.to_csv(HERE / "results" / str(i) / "strict_native.csv", index=False)
    print(i, selected, tab.accepted.sum())


if __name__ == "__main__":
    run(int(sys.argv[1]))
