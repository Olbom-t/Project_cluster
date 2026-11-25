from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from experiments import ROOT, OUT, OLD
from publish10 import KEYS, collect, read


def main():
    expected_n = 0
    for k in KEYS:
        folder = OUT / "real" / k
        summary = read(folder / "summary.csv")
        n = int(summary.n.iloc[0])
        expected_n += n
        labels = read(folder / "labels.csv")
        assert not labels.source_line.duplicated().any() and len(labels) == n
        groups = read(folder / "groups.csv")
        for r in summary.itertuples():
            y = labels[r.mode + "_" + r.direction]
            assert (
                len(y) == n and y.min() == 1 and y.max() == r.k and y.nunique() == r.k
            )
            g = groups[(groups["mode"] == r.mode) & (groups.direction == r.direction)]
            np.testing.assert_array_equal(g.n, np.bincount(y)[1:])
            for h in (5, 10, 15, 20):
                cov = g.loc[g.upper <= h / 100 + 1e-12, "n"].sum() / n
                np.testing.assert_allclose(cov, getattr(r, "c" + str(h)), atol=1e-11)
        grid = read(OUT / "grid" / (k + ".csv"))
        assert (grid.groupby("spec").size() == 16).all()
        assert sorted(grid.k.unique()) == [3, 5, 8, 12, 20, 32, 50, 80]
    moscow = read(OUT / "moscow" / "pairs.csv")
    assert len(moscow) == 64 and moscow.seed.nunique() == 64
    assert moscow.groupby("model").rep.nunique().tolist() == [32, 32]
    power = collect("confirmation_precision/*.csv")
    selected = power[
        (power["mode"] == "adaptive") & (power.R == 96) & (power.status == "checked")
    ]
    assert set(
        selected.loc[selected.pass_ni & ~selected.key.str.startswith("S"), "key"]
    ) == {"07"}
    assert expected_n == 29743
    m = pd.read_csv(ROOT / "CONFIRMATION.csv")
    assert (m[m.target == "new"].groupby(["key", "model"]).rep.nunique() == 32).all()
    assert m[m.target == "new"].seed.nunique() == 128
    assert len(m) == 448
    syn = read(ROOT / "SYNTHETIC.csv")
    assert (
        syn[syn.kind == "adaptive_cluster"].groupby("sc").rep.nunique().tolist()
        == [12] * 7
    )
    assert len(list((OUT / "synthetic_local").glob("*.csv"))) == 84
    assert len(list((OUT / "synthetic_known").glob("*.csv"))) == 48
    for k in KEYS:
        assert (OUT / "sensitivity" / k / "wide_decisions.csv").exists()
    assert len(list((OUT / "exhaustive").glob("*.csv"))) == 13
    assert len(list((OUT / "sensitivity").glob("S*/comparisons.csv"))) == 21
    curves = read(ROOT / "DIMENSIONS.csv")
    assert np.all(
        (curves.whole_c5 <= curves.whole_c10 + 1e-10)
        & (curves.whole_c10 <= curves.whole_c15 + 1e-10)
        & (curves.whole_c15 <= curves.whole_c20 + 1e-10)
    )
    assert all(
        (ROOT / p).stat().st_size > 500
        for p in [
            "TABLES.xlsx",
            "REPORT.md",
            "METHOD.md",
            "SYNTHETIC.md",
            "CONFIRMATION.md",
            "DIMENSIONS.md",
            "dimensions.png",
        ]
    )
    w = load_workbook(ROOT / "TABLES.xlsx", read_only=True)
    assert w["Все УИК"].max_row == 29744 and w["Внешние повторы"].max_row == 449
    assert w["Синтетика"].max_row == len(syn) + 1
    w.close()
    print(
        f"Проверены {expected_n} УИК, 12 массивов, 16 настроек каждого состава, 128 полных внешних выборов, прежние пять гипотез, 84 новые генерации, 13 финальных полных переборов, 21 контроль поискового списка на синтетике, групповые охваты и экспорт Excel."
    )


if __name__ == "__main__":
    main()
