"""Publish paired validation measures with masks retained as strings."""

import json
import pandas as pd
from intake import HERE, FILES


def build():
    sheets = {}
    summaries = []
    for i, stem in FILES.items():
        p = HERE / "results" / str(i)

        def read(k):
            return pd.read_csv(p / (k + ".csv"), dtype={"mask": str, "other": str})

        outcome = json.loads((p / "outcome.json").read_text())
        ga = json.loads((p / "ga1.json").read_text())
        best = read("by_dimension")
        base = best[best["mask"] == "FULL"].iloc[0]
        w = best[best.practical_default].iloc[0]
        redis = read("rediscovery")
        cert = read("certificates")
        cn = read("candidates")
        assert (
            len(best) == (3 if outcome["d"] == 4 else 5)
            and (cn.groupby("dim").winner.sum() == 1).all()
        )
        assert len(read("labels")) == outcome["n"]
        draws = read("replays")
        assert (
            len(draws) == 32 * len(cn)
            and not draws.duplicated(["mask", "model", "rep"]).any()
        )
        assert (draws.groupby(["model", "rep"]).k.nunique() == 1).all()
        row = {
            "id": i,
            "region": stem,
            "УИК": outcome["n"],
            "k": int(w.k),
            "алгоритм": w.alg,
            "размерность полного": int(base.dim),
            "размерность рекомендации": int(w.dim),
            "состав": w.blocks,
            "сохранено/объединено": w.ballot,
            "опущено": w.omitted_names,
            "общий выбор из 12": int(w.default_count),
            "выбор внутри бюджета из 12": int(w.holdout_count),
            "номинации из 24": int(
                redis.loc[redis["mask"] == w["mask"], "nominated"].sum()
            )
            if w["mask"] != "FULL"
            else None,
            "строгое решение": outcome["production"],
            "GA1 во всём семействе": ga["both"],
            "размер семейства GA1": ga["family"],
            "число испытанных сокращений": len(cert),
            "время основного запуска, с": outcome["elapsed_seconds"],
        }
        for field, title in [
            ("q", "Q95"),
            ("c10", "C10"),
            ("sil", "силуэт"),
            ("unjustified", "доля с неположительным запасом"),
            ("validation_hyper_ari", "ARI H"),
            ("validation_multi_ari", "ARI M"),
            ("loss", "макс. потеря TV"),
        ]:
            row[title + " полный"] = base[field]
            row[title + " рекомендация"] = w[field]
        summaries.append(row)
        for k, title in [
            ("by_dimension", "Выбор по размерности"),
            ("candidates", "Все составы"),
            ("comparisons", "Парные разности"),
            ("certificates", "Строгий допуск"),
            ("diagnostics", "Локальная диагностика"),
            ("features", "Удаление позиции"),
            ("pairs", "Пары"),
            ("rediscovery", "Повторная номинация"),
            ("replays", "Повторы"),
            ("labels", "Назначения"),
        ]:
            sheets.setdefault(title, []).append(read(k).assign(id=i))
    tab = pd.DataFrame(summaries)
    sheets = {
        "Итог": tab,
        **{k: pd.concat(v, ignore_index=True) for k, v in sheets.items()},
    }
    for key, label in [
        ("strict_native", "Внутренний допуск 22"),
        ("strict_reselection_witness", "Проверка порога 22"),
    ]:
        evidence = HERE / "results" / "22" / (key + ".csv")
        if evidence.exists():
            sheets[label] = pd.read_csv(evidence, dtype={"mask": str}).assign(id=22)
    for k, title in [
        ("registry", "Реестр"),
        ("control_differences", "Счётчики с расхождением"),
        ("column_map", "Столбцы исходных CSV"),
    ]:
        sheets[title] = pd.read_csv(HERE / (k + ".csv"))
    tab.to_csv(HERE / "summary.csv", index=False)
    with pd.ExcelWriter(HERE / "Validation.xlsx", engine="xlsxwriter") as xls:
        for title, data in sheets.items():
            cols = ["id", *(f for f in data if f != "id")]
            data = data[cols]
            data.to_excel(xls, index=False, sheet_name=title)
            ws = xls.sheets[title]
            ws.freeze_panes(1, 1)
            ws.autofilter(0, 0, len(data), len(data.columns) - 1)
            for j, col in enumerate(data):
                ws.set_column(
                    j,
                    j,
                    min(
                        65,
                        max(
                            12,
                            len(col) + 3,
                            int(data[col].astype(str).str.len().quantile(0.8)) + 2,
                        ),
                    ),
                )
    return tab


if __name__ == "__main__":
    print(build().iloc[:, :9].to_string(index=False))
