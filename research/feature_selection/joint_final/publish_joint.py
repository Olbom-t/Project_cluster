"""Publish paired differences, model-specific intervals and independent local diagnostics."""

import sys
import numpy as np
import pandas as pd
from scipy.stats import t
from paired import HERE, AREA, OUT, BANK, load, old

sys.path.insert(0, str(AREA / "pareto_p1"))
from rule import P1Space

DIRECTIONS = {
    "clustering_full": ("Б", "А"),
    "selection_base": ("В", "А"),
    "clustering_reduced": ("Г", "В"),
    "selection_anchored": ("Г", "Б"),
    "combined": ("Г", "А"),
}
NATIVE = ["q", "c10", "sil", "worst", "bigq", "unrepaired", "margin_nonpositive"]
METRICS = ["q", "c10", "sil", "worst", "bigq", "ari", "J", "weak"]


def local_table(i, table):
    f, x, names, _, _ = load(i)
    c, order = old.canonical(x, names)
    F = old.exact_matrix(c, old.atom(c.shape[1]))
    labels = pd.read_csv(OUT / str(i) / "labels.csv")
    assert labels.source_line.equals(f.source_line.reset_index(drop=True))
    sp = P1Space(F, int(table.mult.iloc[0]))
    y = labels["А FULL"].to_numpy() - 1
    base = sp.describe(F, y)
    output = []
    for mask, group in table.groupby("mask"):
        W = (
            F
            if mask == "FULL"
            else old.exact_matrix(c, old.backmap(old.spec(mask), order))
        )
        for r in group.itertuples():
            z = labels[r.arm + " " + mask].to_numpy() - 1
            g = base if r.arm == "А" else sp.describe(W, z)
            diag = sp.compare(g, base)
            output.append(
                dict(
                    id=i,
                    mask=mask,
                    arm=r.arm,
                    point=r.point,
                    **{
                        k: diag[k]
                        for k in [
                            "harmed",
                            "severe",
                            "maximum",
                            "concentration",
                            "isolated_harms",
                            "replicated_lost",
                        ]
                    },
                )
            )
    return pd.DataFrame(output)


def effects(table, metrics):
    result = []
    for keys, g in table.groupby(["id", "model", "rep"], sort=False):
        for r in g[g.arm == "Г"].itertuples():
            pairs = g[g["mask"].isin(["FULL", r.mask])].set_index("arm")
            for m in metrics:
                series = pairs[m]
                diffs = {
                    k: series.loc[a] - series.loc[b] for k, (a, b) in DIRECTIONS.items()
                }
                diffs["interaction"] = (
                    diffs["clustering_reduced"] - diffs["clustering_full"]
                )
                np.testing.assert_allclose(
                    diffs["interaction"],
                    diffs["selection_anchored"] - diffs["selection_base"],
                    atol=1e-12,
                )
                result.append(
                    dict(
                        id=keys[0],
                        model=keys[1],
                        rep=keys[2],
                        point=r.point,
                        mask=r.mask,
                        metric=m,
                        **diffs,
                    )
                )
    return pd.DataFrame(result)


def generate():
    data = []
    local = []
    selections = []
    decisions = []
    ballot = []
    for i, bank in BANK.groupby("id"):
        d = pd.read_csv(OUT / str(i) / "evaluations.csv")
        assert len(d) == 33 * (2 + 2 * len(bank))
        assert d.groupby(["model", "rep"]).k.nunique().eq(1).all()
        data.append(d)
        local.append(local_table(i, d[d.model == "native"]))
        selections.append(pd.read_csv(OUT / str(i) / "selections.csv"))
        decisions.append(pd.read_csv(OUT / str(i) / "decisions.csv"))
        _, _, names, _, _ = load(i)
        for b in bank.itertuples():
            spec = old.spec(b.mask)

            def positions(s):
                return [str(j + 1) for j in range(len(names)) if s & (1 << j)]

            def titles(s):
                return [v for j, v in enumerate(names) if s & (1 << j)]

            missing = ((1 << len(names)) - 1) ^ sum(spec)
            ballot.append(
                dict(
                    id=i,
                    point=b.point,
                    mask=b.mask,
                    dim=b.dim,
                    source=b.source,
                    blocks=" | ".join("+".join(positions(s)) for s in spec),
                    merged_names=" | ".join(
                        " + ".join(titles(s)) for s in spec if s.bit_count() > 1
                    ),
                    omitted=", ".join(positions(missing)),
                    omitted_names=" | ".join(titles(missing)),
                )
            )
    d = pd.concat(data, ignore_index=True)
    native = d[d.model == "native"]
    rep = d[d.model != "native"]
    nat = effects(native, NATIVE)
    repeated = effects(rep, METRICS)
    intervals = []
    for (i, model, mask, point, metric), g in repeated.groupby(
        ["id", "model", "mask", "point", "metric"]
    ):
        assert len(g) == 16
        for contrast in [*DIRECTIONS, "interaction"]:
            x = g[contrast]
            half = t.ppf(1 - 0.05 / 60, 15) * x.std(ddof=1) / 4
            intervals.append(
                dict(
                    id=i,
                    model=model,
                    point=point,
                    mask=mask,
                    metric=metric,
                    contrast=contrast,
                    R=16,
                    mean=x.mean(),
                    lower=x.mean() - half,
                    upper=x.mean() + half,
                )
            )
    means = rep.groupby(["id", "arm", "mask", "model"], as_index=False).agg(
        **{v: (v, "mean") for v in METRICS}, R=("rep", "size")
    )
    labels = pd.concat(
        [pd.read_csv(OUT / str(i) / "labels.csv").assign(id=i) for i in [5, 7, 17]],
        ignore_index=True,
    )
    result = {
        "quality": native.merge(
            pd.concat(local).drop(columns="point"),
            on=["id", "arm", "mask"],
            validate="one_to_one",
        ),
        "native_effects": nat,
        "stability": means,
        "model_effects": pd.DataFrame(intervals),
        "decisions": pd.concat(decisions),
        "selections": pd.concat(selections),
        "bank": pd.DataFrame(ballot),
        "replays": rep,
        "labels": labels,
    }
    tabs = [
        "Четыре варианта",
        "Эффекты на исходных",
        "Устойчивость",
        "Парные эффекты",
        "Итог",
        "Перевыбор",
        "Составы",
        "Повторы",
        "Метки УИК",
    ]
    out = HERE / "tables"
    out.mkdir(exist_ok=True)
    ru = {
        "id": "ID",
        "point": "Код состава",
        "model": "Модель",
        "arm": "Вариант",
        "n": "УИК",
        "mask": "Маска",
        "dim": "Размерность",
        "rep": "Повтор",
        "metric": "Показатель",
        "q": "Q95",
        "sil": "Силуэт",
        "weak": "Доля слабых УИК",
        "unrepaired": "Нарушения назначений CM1.2-D",
        "failures": "Причины отказа",
        "harmed": "Пострадавших P1-D",
        "severe": "Из них с потерей более 5 п. п.",
        "maximum": "Максимальная локальная потеря",
        "clustering_full": "Б−А",
        "selection_base": "В−А",
        "clustering_reduced": "Г−В",
        "selection_anchored": "Г−Б",
        "combined": "Г−А",
        "interaction": "(Г−В)−(Б−А)",
        "alg": "Алгоритм 12.0-D",
        "contrast": "Сравнение",
        "accepted": "Внутренний допуск",
        "lower": "Нижняя граница",
        "upper": "Верхняя граница",
    }
    with pd.ExcelWriter(HERE / "Joint_final.xlsx", engine="xlsxwriter") as w:
        for (f, data), title in zip(result.items(), tabs):
            data.to_csv(out / (f + ".csv"), index=False)
            data.rename(columns=ru).to_excel(w, sheet_name=title, index=False)
            ws = w.sheets[title]
            ws.freeze_panes(1, 2)
            ws.autofilter(0, 0, len(data), len(data.columns) - 1)
            for j, k in enumerate(data):
                ws.set_column(j, j, min(46, max(12, len(ru.get(k, k)) + 2)))


if __name__ == "__main__":
    generate()
