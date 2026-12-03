"""Publish finite-bank Pareto sets, witnesses of dominance and admission diagnostics."""

import json
import numpy as np
import pandas as pd
from rule import HERE, S1, pareto

OUT = HERE / "results"
ORIG = pd.read_csv(S1 / "results/summary.csv").set_index("id")
OBJECTS = [
    "id",
    "mask",
    "dim",
    "alg",
    "k",
    "q",
    "fraction",
    "maximum",
    "concentration",
    "dominator",
    "pareto",
    "native",
    "failed",
]


def sheets():
    comparisons = []
    data = []
    all_groups = []
    parts = []
    features = (
        pd.read_csv(S1 / "results/evaluations.csv").set_index(["id", "mask"]).blocks
    )
    summaries = []
    for i, base in ORIG.iterrows():
        a = pd.read_csv(OUT / str(i) / "native.csv", keep_default_na=False)
        prev = pd.read_csv(S1 / "results" / str(i) / "native.csv")
        assert set(prev["mask"]) == set(a["mask"]) and len(prev) == len(a)
        np.testing.assert_allclose(
            a.set_index("mask").sort_index().q,
            prev.set_index("mask").sort_index().q,
            atol=1e-12,
            rtol=0,
        )
        inv = pd.read_csv(OUT / str(i) / "components.csv").set_index("component")
        baseline = json.loads(a.ref_parts.iloc[0])
        assert all(json.loads(v) == baseline for v in a.ref_parts)

        def record_parts(mask, records):
            for ix, n, kept in records:
                assert inv.loc[ix, "size"] == n
                parts.append(
                    dict(
                        id=i,
                        mask=mask,
                        component=ix,
                        size=n,
                        kept=kept,
                        **inv.loc[
                            ix, ["diameter", "nearest_external", "source_lines", "uiks"]
                        ].to_dict(),
                    )
                )

        record_parts("FULL", baseline)
        a["blocks"] = [features.loc[(i, m)] for m in a["mask"]]
        concentration_large = []
        for row in a.itertuples():
            counts = json.loads(row.group_counts)
            concentration_large.append(
                max(h / n for count in counts.values() for _, n, h in count if n >= 10)
            )
            record_parts(row.mask, json.loads(row.parts))
            for side, count in json.loads(row.group_counts).items():
                assert (
                    sum(n for _, n, _ in count) == row.n
                    and sum(h for _, _, h in count) == row.harmed
                )
                for label, n, h in count:
                    all_groups.append(
                        dict(
                            id=i,
                            mask=row.mask,
                            side=side,
                            label=label,
                            size=n,
                            harmed=h,
                            fraction=h / n,
                            budget=n // 10,
                            over=h > n // 10,
                        )
                    )
        a["max_fraction_groups_10plus"] = concentration_large
        a = a.drop(columns=["group_counts", "parts", "ref_parts"])
        baseline_row = dict(
            id=i,
            mask="FULL",
            blocks="1–14",
            max_fraction_groups_10plus=0.0,
            dim=13,
            alg=base.alg_full,
            k=base.k_full,
            q=base.Q95_full,
            c10=base.C10_full,
            n=int(base.n),
            fraction=0.0,
            maximum=0.0,
            concentration=0.0,
            harmed=0,
            severe=0,
            isolated_harms=0,
            singleton_joined=sum(n == 1 and not g for _, n, g in baseline),
            replicated_lost=sum(n > 1 and not g for _, n, g in baseline),
            methods="12.0-D",
            native=False,
            inner=False,
            failed="reference",
        )
        # Use the same stored precision for both sides on the empirical front.
        baseline_row["q"] = a.ref_q.iloc[0]
        pts = pd.concat([pd.DataFrame([baseline_row]), a], ignore_index=True)
        pts["dominator"] = pareto(pts)
        pts["pareto"] = pts.dominator.eq("")
        for idx, r in pts.iterrows():
            if r.dominator:
                p = pts[pts["mask"] == r.dominator].iloc[0]
                v = np.round(
                    r[["q", "fraction", "maximum", "concentration"]].astype(float), 12
                )
                w = np.round(p[v.index].astype(float), 12)
                assert (w <= v).all() and (w < v).any()
        pts["point"] = [
            "полный" if m == "FULL" else f"{i}-{j:02}"
            for j, m in enumerate(pts["mask"])
        ]
        data.append(pts)
        testing = pts[pts["mask"] != "FULL"].copy()
        reasons = testing.failed.map(lambda s: set(s.split(",")) if s else set())
        subsets = {"все": np.ones(len(testing), dtype=bool)}
        for src in ["mass", "variance", "CM1.2-D"]:
            subsets[src] = testing.methods.str.split("|", regex=False).map(
                lambda items: src in items
            )
        for src, sel in subsets.items():
            t = testing[sel]
            comparisons.append(
                dict(
                    id=i,
                    source=src,
                    masks=len(t),
                    pareto=sum(t.pareto),
                    global_gain=sum(t.qpath | t.cpath),
                    min_Q95=t.q.min(),
                    max_Q95=t.q.max(),
                    min_harmed=t.harmed.min(),
                    min_maximum=t.maximum.min(),
                    min_concentration=t.concentration.min(),
                    native=sum(t.native),
                    inner=sum(t.inner),
                )
            )
        summaries.append(
            dict(
                id=i,
                region=base.region,
                n=base.n,
                budget=int(base.n) // 20,
                masks=len(a),
                pareto="/".join(pts.loc[pts.pareto, "point"]),
                front=int(pts.pareto.sum()),
                full_Q95=baseline_row["q"],
                min_maximum=testing.maximum.min(),
                min_concentration=testing.concentration.min(),
                min_fraction=testing.fraction.min(),
                native=sum(testing.native),
                inner=sum(testing.inner),
                isolated=sum(n == 1 for _, n, _ in baseline),
                replicated=sum(n > 1 for _, n, _ in baseline),
                full_single_joined=baseline_row["singleton_joined"],
                full_rare_lost=baseline_row["replicated_lost"],
                **{
                    "fail_" + key: int(sum(key in s for s in reasons))
                    for key in [
                        "hard",
                        "population",
                        "group",
                        "isolate",
                        "replicated",
                        "pairs",
                        "sign",
                        "gain",
                        "gain_local",
                    ]
                },
            )
        )
    points = pd.concat(data, ignore_index=True)
    results = {
        "summary": pd.DataFrame(summaries),
        "front": points[points.pareto][["point", "blocks", *OBJECTS]],
        "all": points,
        "comparison": pd.DataFrame(comparisons),
        "groups": pd.DataFrame(all_groups),
        "components": pd.DataFrame(parts),
        "controls": pd.read_csv(OUT / "controls.csv", keep_default_na=False),
        "control_repeats": pd.read_csv(
            OUT / "control_repeats.csv", keep_default_na=False
        ),
    }
    return results


if __name__ == "__main__":
    names = [
        "Сводка",
        "Фронты Парето",
        "Все варианты",
        "Методы",
        "Группы",
        "Компоненты",
        "Контроли",
        "Повторы контроля",
    ]
    with pd.ExcelWriter(HERE / "P1.xlsx", engine="openpyxl") as writer:
        for (f, d), name in zip(sheets().items(), names):
            if f not in {"controls", "control_repeats"}:
                d.to_csv(OUT / (f + ".csv"), index=False)
            labels = {
                "id": "ID",
                "point": "Обозначение",
                "blocks": "Признаки по позициям бюллетеня",
                "mask": "Маска",
                "alg": "Алгоритм",
                "dim": "Размерность",
                "q": "Q95",
                "ref_q": "Q95 полного профиля",
                "fraction": "Доля пострадавших",
                "maximum": "Максимальная потеря",
                "concentration": "Максимум доли в группе",
                "dominator": "Доминирующая маска",
                "pareto": "Фронт Парето" if f == "summary" else "На фронте",
                "native": "Первичный допуск",
                "failed": "Нарушенные условия",
                "harmed": "Пострадавших УИК",
                "front": "Точек на фронте",
                "source": "Метод отбора",
                "n": "УИК",
                "budget": "Бюджет умеренных потерь",
                "size": "Число УИК в группе",
                "side": "Сторона сравнения",
                "label": "Номер группы",
                "region": "Регион",
                "max_fraction_groups_10plus": "Макс. доля в группах от 10 УИК",
                "local_bad": "Локальные нарушения S1-D",
                "masks": "Проверено составов",
                "inner": "Парный допуск",
                "methods": "Источники состава",
                "kept": "Компонента выделена целиком",
                "nearest_external": "Ближайшая внешняя УИК, TV",
                "singleton_joined": "Изолятов в группах с соседями",
                "replicated_lost": "Нарушено повторяющихся компонент",
            }
            d.rename(columns=labels).to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "C2"
            ws.auto_filter.ref = ws.dimensions
            for heading, column in zip(d.columns, ws.columns):
                ws.column_dimensions[column[0].column_letter].width = min(
                    65, max(11, max(len(str(c.value or "")) for c in column) + 2)
                )
                if heading in {
                    "q",
                    "fraction",
                    "maximum",
                    "concentration",
                    "min_fraction",
                    "min_maximum",
                    "min_concentration",
                    "full_Q95",
                    "c10",
                    "min_Q95",
                    "max_Q95",
                    "max_fraction_groups_10plus",
                    "nearest_external",
                    "diameter",
                }:
                    for cell in column[1:]:
                        cell.number_format = "0.00%"
