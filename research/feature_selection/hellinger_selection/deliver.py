"""Reproduce the tables from saved labels and paired records, without fitting."""

import pandas as pd
import numpy as np
from pathlib import Path
from openpyxl.styles import PatternFill, Font, Alignment
from openpyxl.utils import get_column_letter
from experiment import f, select, ROOT

P = ROOT / "7"
bank = pd.read_csv(P / "bank.csv")
native = pd.read_csv(P / "comparison.csv")
pairs = pd.concat(pd.read_csv(p) for p in sorted(P.glob("pair_*.csv")))
match = pd.read_csv(P / "matched.csv")
assert len(pairs) == 48 and not pairs.duplicated(["arm", "seed"]).any()
assert set(pairs.seed) == set(match.seed)
assert (
    select(bank)[1].query("winner")["mask"].iloc[0]
    == native.loc[native.arm == "tree_auto", "mask"].iloc[0]
)
curves = select(bank)[0]
means = pairs.groupby(["arm", "model"]).mean(numeric_only=True).reset_index()
means.to_csv(P / "replay_summary.csv", index=False)
keys = {
    "tree_full": "full",
    "tree_auto": "reselect",
    "tree_signal": "signal_rule",
    "tree_equal": "equal_native",
}


def summary(code, arm):
    q = native.query("arm==@code").iloc[0].to_dict()
    q["mode"] = arm
    src = pairs if code.startswith("tree_") else match
    good = labs[code + "_c"] & (labs[code + "_a"] > 0)
    for h, m in enumerate(["hyper", "multi"]):
        ss = src[(src.arm == arm) & (src.model == m)]
        assert len(ss) == 4
        for a in ("ari", "J"):
            q[a + str(h)] = ss[a].mean()
        if code.startswith("tree_"):
            peer = []
            for j in range(4):
                with np.load(P / f"pair_{h}{j}.npz") as raw:
                    ar, J, _ = f.chance(labs[code], raw[arm], 114500 + j)
                    t = ss[ss.rep == j].iloc[0]
                    np.testing.assert_allclose([ar, J.mean()], [t.ari, t.J], atol=1e-10)
                    peer.append(J)
            good &= np.mean(peer, axis=0) >= 0.50
        elif good.any():
            good &= (
                np.mean(
                    [np.load(P / f"peer_{code}_{h}{j}.npy") for j in range(4)], axis=0
                )
                >= 0.50
            )
    q["reliable"] = good.mean()
    sizes = list(map(int, q["sizes"].split()))
    assert sum(sizes) == 4103 and len(sizes) == q["k"]
    q.update(nmin=min(sizes), nmax=max(sizes), single=sizes.count(1))
    return q


with np.load(P / "outcomes.npz") as labs:
    table = pd.DataFrame(
        [summary(code, keys.get(code, code)) for code in native.arm]
        + [summary("tree_auto", "fixed"), summary("tree_signal", "signal_fixed")]
    )
table.to_csv(P / "results.csv", index=False)
base = pairs[pairs.arm == "full"].set_index("seed")
lines = []
for arm in ["reselect", "fixed", "signal_rule", "signal_fixed", "equal_native"]:
    delta = pairs[pairs.arm == arm].set_index("seed")
    for col in [
        "ari",
        "J",
        "q",
        "worst",
        "bigq",
        "sil",
        "c10",
        "c15",
        "c20",
        "margin",
        "unjustified",
        "k",
    ]:
        delta[col] = delta[col] - base[col]
    lines.append(delta.reset_index())
delta = pd.concat(lines)
delta.to_csv(P / "paired_differences.csv", index=False)
print(
    table[["mode", "ari0", "ari1", "J0", "J1", "reliable", "nmin", "nmax", "single"]]
    .round(4)
    .to_string(index=False)
)
print(
    delta.query('arm=="reselect"').groupby("model")[["ari", "J", "q", "worst"]].mean()
)
labels = {
    "full": "Дерево · полный",
    "reselect": "Дерево · переотбор",
    "fixed": "Дерево · закреплён r9",
    "signal_rule": "Сигнал ширины · переотбор",
    "signal_fixed": "Сигнал ширины · закреплён r6",
    "equal_native": "Дерево · слияние 11+12",
    "base_full": "12.0-D · полный",
    "base_a18": "12.0-D · a18 без остатка",
}
titles = {
    "mode": "Режим",
    "arm": "Вариант",
    "dim": "r",
    "k": "k",
    "q": "Q95",
    "worst": "Худший",
    "bigq": "Крупнейшая Q95",
    "margin": "Медиана запаса",
    "sil": "Силуэт",
    "unjustified": "U",
    "harm": "За малым допуском",
    "hard": "Выше 5 п. п.",
    "isolate": "Изоляты",
    "concentration": "Макс. доля ущерба",
    "max_harm": "Макс. ущерб",
    "reliable": "Надёжны",
    "ari0": "ARI H",
    "ari1": "ARI M",
    "J0": "J* H",
    "J1": "J* M",
    "nmin": "Мин. n",
    "nmax": "Макс. n",
    "single": "Одиночки",
    "sizes": "Размеры групп",
    "blocks": "Блоки • номера бюллетеня",
    "mask": "Маска",
    "trainH": "ARI H настройка",
    "trainM": "ARI M настройка",
    "rank_vector": "Ранги",
    "winner": "Лидер r",
    "loss": "Потеря TV",
    "ari": "ARI",
    "J": "J*",
    "model": "Модель",
    "rep": "Повтор",
    "seed": "Семя",
    "HM_ARI": "ARI архив",
    "weak": "Слабые",
    "c10": "C10",
    "c15": "C15",
    "c20": "C20",
}
pct = {
    "q",
    "worst",
    "bigq",
    "loss",
    "margin",
    "unjustified",
    "c10",
    "c15",
    "c20",
    "concentration",
    "reliable",
    "max_harm",
    "weak",
}


def add(name, df):
    a = df.copy()
    for c in ("arm", "mode"):
        if c in a:
            a[c] = a[c].replace(labels)
    a.rename(columns=titles).to_excel(book, sheet_name=name, index=False, na_rep="—")
    sh = book.sheets[name]
    sh.freeze_panes = "B2"
    sh.auto_filter.ref = sh.dimensions
    sh.sheet_view.showGridLines = False
    for j, key in enumerate(a.columns, 1):
        col = get_column_letter(j)
        sh.column_dimensions[col].width = max(
            11,
            len(titles.get(key, key)) + 4,
            min(75, max(a[key].astype(str).map(len)) + 3)
            if a[key].dtype == "object"
            else 12,
        )
        for i in range(1, len(a) + 2):
            cell = sh.cell(i, j)
            cell.fill = PatternFill(
                "solid",
                fgColor="15354F"
                if i == 1
                else (
                    "E4F4EF"
                    if name == "Сравнение" and i in (4, 5)
                    else ("EFF4F9" if i % 2 else "FFFFFF")
                ),
            )
            cell.font = Font(
                name="Calibri",
                size=11,
                color="FFFFFF" if i == 1 else "183749",
                bold=i == 1,
            )
            if i > 1 and key in pct:
                cell.number_format = "0.00%"
            elif (
                i > 1
                and isinstance(cell.value, float)
                and key not in ("harm", "hard", "isolate")
            ):
                cell.number_format = "0.0000"
    sh.row_dimensions[1].height = 23


with pd.ExcelWriter(ROOT / "Comparison.xlsx", engine="openpyxl") as book:
    add(
        "Сравнение",
        table[
            [
                "mode",
                "dim",
                "k",
                "q",
                "worst",
                "c10",
                "c15",
                "c20",
                "sil",
                "margin",
                "unjustified",
                "ari0",
                "ari1",
                "J0",
                "J1",
                "reliable",
                "harm",
                "hard",
                "max_harm",
                "concentration",
                "isolate",
                "nmin",
                "nmax",
                "single",
                "bigq",
                "blocks",
                "sizes",
            ]
        ],
    )
    add(
        "Пояснения",
        pd.DataFrame(
            {
                "Поле": [
                    "Сравнение",
                    "Переотбор",
                    "Сигнал ширины",
                    "Дерево · слияние 11+12",
                    "hierarchyK",
                    "full / auto / signal / equal",
                    "U",
                    "Ущерб",
                    "Надёжны",
                    "Архив",
                    "Парные изменения",
                    "—",
                ],
                "Интерпретация": [
                    "Исходная форма и 4+4 свежих повтора. У 12.0-D параметры закреплены.",
                    "Полный выбор в заданном банке. Архивная часть банка фиксирована.",
                    "Лучший по рангам среди улучшивших ширину. При отказе полный профиль.",
                    "Совпадение k=14 только на исходном файле. Состав закреплён.",
                    "Иерархия 12.0-D при заданном числе групп K.",
                    "Полный / блоки r9 / блоки r6 / слияние 11+12.",
                    "Неположительный запас или одиночное назначение.",
                    "К полному профилю своего метода при том же k иерархии или свободном k дерева.",
                    "Группа C10, запас >0, средний J* ≥0,50 отдельно в H и M.",
                    "12+12. Перевыбор настроек 12.0-D, состав закреплён.",
                    "Вариант минус полное дерево на одном входе.",
                    "Неприменимо. Полный профиль служит базой ущерба.",
                ],
            }
        ),
    )
    add(
        "Банк",
        curves[
            [
                "dim",
                "blocks",
                "k",
                "q",
                "worst",
                "c10",
                "sil",
                "unjustified",
                "loss",
                "trainH",
                "trainM",
                "rank_vector",
                "winner",
                "mask",
            ]
        ],
    )
    add(
        "Дерево по моделям",
        means[
            [
                "arm",
                "model",
                "ari",
                "J",
                "dim",
                "k",
                "q",
                "worst",
                "c10",
                "c15",
                "c20",
                "sil",
                "unjustified",
                "margin",
            ]
        ],
    )
    add("Повторы", pairs)
    add("Парные изменения", delta.drop(columns=["mask", "sizes", "dim"]))
    add("Общий k", match)
    add("Архив", pd.read_csv(P / "holdout.csv"))
