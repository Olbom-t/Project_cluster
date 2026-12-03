"""Publish real results, source comparisons and positive-control reproducibility."""

from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
P = HERE / "results"
REG = {
    3: "Краснодарский край",
    5: "Москва",
    7: "Московская область",
    14: "Иркутская область",
    17: "Волгоградская область",
}


def features(mask):
    s = [int(h) for h in mask.split(".")]

    def parts(h):
        return "+".join(str(j + 1) for j in range(14) if (h >> j) & 1)

    return " | ".join(parts(h) for h in s) + (
        " / исключены " + parts(16383 ^ sum(s)) if sum(s) != 16383 else ""
    )


def run():
    data = pd.concat(
        [pd.read_csv(P / str(i) / "native.csv") for i in REG], ignore_index=True
    )
    data = data.merge(
        pd.read_csv(P / "peer_check.csv"), on=["id", "mask"], validate="one_to_one"
    )
    data["blocks"] = data["mask"].map(features)
    base = pd.read_csv(HERE.parent / "cm1_near/results/summary.csv").set_index("id")
    sums = []
    compare = []
    for i, g in data.groupby("id"):
        sums.append(
            dict(
                id=i,
                region=REG[i],
                n=base.loc[i, "n"],
                masks=len(g),
                Q95_full=g.ref_q.iloc[0],
                C10_full=g.ref_c10.iloc[0],
                alg_full=base.loc[i, "baseline"],
                k_full=base.loc[i, "k"],
                gain=int((g.qpath | g.cpath).sum()),
                local_min=g.local_bad.min(),
                local_max=g.local_bad.max(),
                native=int(g.native.sum()),
                inner=int(g.inner.sum()),
                reverse_native=int(g.reverse_native.sum()),
                full_islands_lost=g.ref_damaged.iloc[0],
            )
        )
        compare.append(
            dict(
                id=i,
                source="12.0-D, полный профиль",
                candidates=1,
                minimum_Q95=g.ref_q.iloc[0],
                maximum_Q95=g.ref_q.iloc[0],
                decision="контроль",
                old_decision="полный профиль",
                islands_lost=g.ref_damaged.iloc[0],
            )
        )
        for source, label in [
            ("CM1.2-D", "Номинации CM1.2-D"),
            ("mass", "Слияние по средней доле"),
            ("variance", "Исключение по дисперсии"),
            ("archived_gain", "Архивный выигрыш, отказ по назначениям"),
            ("ALL", "Все кандидатные маски S1-D"),
        ]:
            t = (
                g
                if source == "ALL"
                else g[
                    g.methods.str.split("|", regex=False).map(
                        lambda items: source in items
                    )
                ]
            )
            assert not t.previous_failures.isna().any()
            compare.append(
                dict(
                    id=i,
                    source=label,
                    candidates=len(t),
                    minimum_Q95=t.q.min(),
                    maximum_Q95=t.q.max(),
                    local_min=t.local_bad.min(),
                    local_max=t.local_bad.max(),
                    native=int(t.native.sum()),
                    full_preferred=int(t.reverse_native.sum()),
                    old_decision="отказ всем составам",
                    decision="превосходство не установлено"
                    if not t.native.any() and not t.reverse_native.any()
                    else "см. нативные оценки",
                )
            )
    controls = pd.read_csv(P / "controls.csv", keep_default_na=False).merge(
        pd.read_csv(P / "legacy_control.csv", keep_default_na=False),
        on=["case", "mode"],
        validate="one_to_one",
    )
    tables = {
        "Сводка": pd.DataFrame(sums),
        "Сравнение": pd.DataFrame(compare),
        "Составы": data,
        "Контроли": controls,
        "Повторы контроля": pd.read_csv(P / "positive_control_replays.csv"),
    }
    tables["Сводка"].to_csv(P / "summary.csv", index=False)
    tables["Сравнение"].to_csv(P / "comparison.csv", index=False)
    data.to_csv(P / "evaluations.csv", index=False)
    columns = {
        "id": "ID",
        "n": "УИК",
        "region": "Регион",
        "masks": "Проверено составов",
        "gain": "Путь глобального улучшения",
        "local_min": "Мин. локальных нарушений",
        "local_max": "Макс. локальных нарушений",
        "native": "Нативных побед / победа",
        "inner": "Внутренний допуск",
        "reverse_native": "Обратных побед / победа",
        "islands": "Отделённых компонент",
        "island_single": "Одноэлементных компонент",
        "damaged": "Нарушена целостность компонент",
        "ref_damaged": "Нарушено у базы",
        "q": "Q95 кандидата",
        "ref_q": "Q95 базы",
        "local_bad": "УИК с ухудшением",
        "mask": "Маска",
        "blocks": "Состав по позициям бюллетеня",
        "source": "Источник",
        "local_improved": "УИК с улучшением",
        "failed": "Причины отказа",
        "full_islands_lost": "Нарушено компонент у базы",
        "previous_failures": "Отказы CM1.2-D",
        "methods": "Источники номинации",
    }
    with pd.ExcelWriter(HERE / "S1.xlsx", engine="openpyxl") as writer:
        for name, tab in tables.items():
            tab.rename(columns=columns).to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "C2"
            ws.auto_filter.ref = ws.dimensions
            for key, col in zip(tab.columns, ws.columns):
                ws.column_dimensions[col[0].column_letter].width = min(
                    65, max(9, max(len(str(c.value or "")) for c in col) + 1)
                )
                if key in [
                    "q",
                    "ref_q",
                    "c10",
                    "ref_c10",
                    "Q95_full",
                    "C10_full",
                    "minimum_Q95",
                    "maximum_Q95",
                    "former_Q",
                    "current_Q",
                    "gain_Q",
                    "gain_C",
                    "max_dQ",
                    "max_dA",
                    "max_dU",
                ]:
                    for cell in col[1:]:
                        cell.number_format = "0.00%"


if __name__ == "__main__":
    run()
