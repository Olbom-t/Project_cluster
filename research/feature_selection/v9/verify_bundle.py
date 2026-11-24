"""Release checks independent of the numerical selector."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import load_workbook

root = Path(__file__).resolve().parent
r = root / "results"
totals = pd.read_csv(root / "SUMMARY.csv", dtype={"key": str, "s": str})
assert len(totals) == 12 and totals.n.sum() == 29743
assert set(totals.loc[totals.dim < totals.d - 1, "key"]) == {"09", "12"}
for row in totals.itertuples():
    frame = pd.read_csv(r / row.key / "labels.csv")
    assert (
        len(frame) == row.n and frame.uik.is_unique and frame.group.nunique() == row.k
    )
    assert len(pd.read_csv(r / "outer" / (row.key + ".csv"))) == 4
curves = pd.read_csv(root / "DIMENSIONS.csv", dtype={"key": str, "s": str})
assert len(curves) == 384
for (key, mode, direction), x in curves.groupby(["key", "mode", "direction"]):
    d = totals.loc[totals.key == key, "d"].item()
    assert set(x.dim) == set(range(1, d))
    assert set(x.reps) <= {2, 24}
syn = pd.read_csv(root / "SYNTHETIC.csv")
assert len(list((r / "synthetic").glob("case_*.csv"))) == 156
assert len(list((r / "outer").glob("S*.csv"))) == 26
assert len(list((r / "pool_check").glob("*_external.csv"))) == 28
assert len(pd.read_csv(r / "closure.csv")) == 17
assert syn[syn.method == "9_adaptive_cluster_NI"].reduced.sum() == 54
wc = load_workbook(root / "TABLES.xlsx", read_only=True)
for sheet, n in [
    ("Метки 29743", 29743),
    ("Все размерности", 384),
    ("Синтетика по генерациям", 2184),
    ("Весь выбор на выборах", 48),
    ("Общий список повторы", 112),
]:
    assert wc[sheet].max_row == n + 1, (sheet, wc[sheet].max_row)
wc.close()
print(
    "Проверены 12 массивов, 29 743 метки, 384 строки сравнения размерностей, 156 генераций и экспорт Excel."
)
