import json
import numpy as np
import pandas as pd
from method import ROOT

R = ROOT / "results"


def readglob(pattern):
    return pd.concat(
        [pd.read_csv(f) for f in sorted(R.glob(pattern))], ignore_index=True
    )


def md(df):
    def fmt(x):
        if isinstance(x, (bool, np.bool_)):
            return "да" if x else "нет"
        if pd.isna(x):
            return "—"
        if isinstance(x, (float, np.floating)):
            return ("%.3f" % x).replace(".", ",")
        return str(x).replace("|", " / ")

    return (
        "\n".join(
            [
                "|" + "|".join(df.columns) + "|",
                "|" + "|".join(["---"] * len(df.columns)) + "|",
            ]
            + [
                "|" + "|".join(fmt(i) for i in row) + "|"
                for row in df.itertuples(index=False, name=None)
            ]
        )
        + "\n"
    )


def document(name, sections):
    (ROOT / (name + ".md")).write_text("\n\n".join(sections).rstrip() + "\n", encoding="utf-8")


def main():
    panels = readglob("panels_*.csv").assign(grid="короткая")
    ext = readglob("extended_*.csv").assign(grid="расширенная")
    panel = pd.concat([panels, ext])
    panel["alg_same"] = panel.algorithm == panel.selected
    panel["k_same"] = panel.k == panel.new_k
    combined = panel.groupby(
        ["grid", "key", "mode", "algorithm", "k", "model"], as_index=False
    ).agg(
        Q95=("q95", "first"),
        ARI=("ari", "mean"),
        fixed=("fixed", "mean"),
        alg_same=("alg_same", "mean"),
        k_same=("k_same", "mean"),
        search_s=("search_s", "first"),
        peak_MiB=("peak_MiB", "first"),
    )
    cross = readglob("cross_*.csv")
    document(
        "PANELS",
        [
            "# Выбор параметров и состав панели",
            "Коды 05 и 07 — думские Москва и Московская область, 09 и 10 — Орловская область, Дума и президент, 12 — Ростовская область, президент. A использует одну панель, B три панели, C весь массив. Q95 приведён как доля. ARI — среднее после полного перевыбора, fixed — те же реализации с фиксированными параметрами. alg_same и k_same — доли совпадений с исходной настройкой. По три внешних реализации на сценарий. peak_MiB — пик отдельного процесса за весь опыт, search_s — первый поиск, включая возможный прогрев JIT. Время измерено на разделяемом Linux-хосте.",
            md(combined),
            "## Перекрёстный эксперимент",
            "Один и тот же набор УИК оценён двумя потоками возмущений. В сравнении панелей одновременно меняются состав и его взаимодействие с шумом. Два потока дают диагностическую оценку, недостаточную для точного разложения дисперсии.",
            md(cross),
        ],
    )
    cal = pd.read_csv(R / "calibration_pairs.csv")
    body = [
        "# Калибровка умеренных различий",
        "TV — минимальная доля действительных голосов, которую пришлось бы перераспределить между вариантами бюллетеня, чтобы совместить два профиля. Для каждого уровня приведены две реальные пары. В таблицах указаны проценты действительных голосов. TV рассчитана до округления. При выборе пары минимизировалось отклонение от ориентира среди 100 000 воспроизводимо выбранных пар. Такой пример показывает масштаб различия, его частоту он не оценивает.",
    ]
    for key, group in cal.groupby("key"):
        body += [
            "## " + ("Москва, Дума" if key == 5 else "Московская область, президент")
        ]
        names = json.loads(group.names.iloc[0])
        body += [
            "Порядок координат в бюллетене\n\n"
            + "\n".join(
                (name if name.startswith(str(i) + ".") else f"{i}. {name}")
                for i, name in enumerate(names, 1)
            )
        ]
        x = group[["target", "actual", "uik", "valid"]].copy()
        x.iloc[:, :2] = x.iloc[:, :2] * 100
        x.columns = ["Ориентир, п. п.", "TV, п. п.", "УИК", "Голосов"]
        for i in range(len(names)):
            x[str(i + 1)] = [round(100 * json.loads(row)[i], 2) for row in group.shares]
        body += [md(x)]
    document("PAIRS", body)
    hist = pd.read_csv(R / "audited_reductions.csv")
    sens = pd.read_csv(R / "archive_sensitivity.csv")
    real = readglob("features_*.csv")
    syn = readglob("synth_[1-8]*.csv")
    checks = readglob("synthchecks_*.csv")
    so = readglob("synthouter_*.csv")

    def sensitivity(a, ids):
        rows = []
        for scale in [0.5, 1, 2]:
            for key, g in a.groupby(ids):
                flag = np.ones(len(g), bool)
                for field in ["q95", "own", "sil_loss"]:
                    flag &= g["upper_" + field] <= scale * g["budget_" + field] + 1e-12
                flag &= (
                    (g.loss99 <= scale * 0.02 + 1e-12)
                    & (g.hyper_lo >= -scale * 0.02 - 1e-12)
                    & (g.multi_lo >= -scale * 0.02 - 1e-12)
                )
                rows.append(
                    dict(
                        zip(ids, key if isinstance(key, tuple) else [key]),
                        scale=scale,
                        minimal=flag.all(),
                        conservative=(flag & g.gain).all(),
                    )
                )
        return pd.DataFrame(rows)

    rs = sensitivity(real, ["key"])
    ss = sensitivity(checks, ["sc", "rep"])
    legacy = pd.read_csv(R / "legacy_synthetic.csv")
    depth = pd.read_csv(R / "depth.csv")
    ora = pd.read_csv(R / "oracle.csv")
    split = pd.read_csv(R / "split_diagnostic.csv")
    synth_summary = syn.groupby(["sc", "method"], as_index=False)[
        [
            "full",
            "retained",
            "wrong",
            "exact_target",
            "truth_ARI",
            "fixed_H",
            "fixed_M",
            "q95",
            "loss99",
            "rank",
            "dim",
        ]
    ].mean()
    sc_names = {
        1: "Все контрасты",
        2: "Дублированный блок",
        3: "Нестабильная пара",
        4: "Малый уникальный контраст",
        5: "Континуум",
        6: "Шумовой блок 2%",
        7: "Шумовой блок 16%",
        8: "Шумовой блок 55%",
    }

    def describe(df):
        return df.rename(
            columns={
                "sc": "Сценарий",
                "method": "Метод",
                "full": "Частота полного",
                "retained": "Сохранены полезные",
                "wrong": "Ошибочное затрагивание",
                "exact_target": "Найдена пара",
                "truth_ARI": "ARI истины",
                "fixed_H": "ARI-H повтор",
                "fixed_M": "ARI-M повтор",
                "q95": "Q95 TV",
                "loss99": "Q99 потери",
                "rank": "Аффинный ранг",
                "dim": "Размерность образа",
            }
        )

    ssyn = synth_summary.copy()
    ssyn.sc = ssyn.sc.map(sc_names)
    measured = so.groupby(["sc", "model"], as_index=False)[
        ["agreement", "same_parameters", "ari", "truth_ARI"]
    ].mean()
    document(
        "SYNTHETIC",
        [
            "# Контрольные задачи и сравнения",
            "Три независимые генерации на строку метода, 180 УИК на генерацию. ARI истины сравнивает с заданным классом. ARI-H/M повтор сравнивает с исходной разметкой при фиксированном k. Ранги и размерность усреднены по генерациям. Для единичного удаления на симплексе не было бы выигрыша в числе степеней свободы. Поэтому в обычных координатных фильтрах удаляются две доли; их сумма восстанавливается по замыканию, их отдельные величины теряются. Для одинаковой размерности приведены также версии, объединяющие две низкоприоритетные доли. «Сохранены полезные» считает уникальные сигнальные координаты, оставшиеся отдельными. Затрагивание сигнальной координаты — операционный индикатор, снижение ARI истины показывается независимо. В сценарии 2 пара содержит сигнал совместно, его сохранение контролируется точностью восстановления класса.",
            md(describe(ssyn)),
            "## Повтор всей процедуры",
            "agreement — частота идентичного решения о составе. При трёх генерациях и трёх внешних шумах на модель знаменатель равен девяти.",
            md(measured),
            "## Принудительное вмешательство в известную пару",
            "Эти расчёты используют знание генератора только для диагностики причин отказа. Геометрия всегда измерена на исходном полном профиле.",
            md(
                ora.groupby(["sc", "operation"], as_index=False)[
                    [
                        "base_ARI",
                        "oracle_ARI",
                        "loss99",
                        "q95",
                        "base_q95",
                        "hyper_delta",
                        "multi_delta",
                    ]
                ].mean()
            ),
            "## Глубина подсчёта при фиксированных вероятностях",
            md(
                depth.groupby("depth", as_index=False)[
                    ["noise_to_signal", "truth_ARI", "q95", "hyper", "multi"]
                ].mean()
            ),
            "## Чувствительность допуска",
            md(
                ss.groupby(["sc", "scale"], as_index=False)[
                    ["minimal", "conservative"]
                ].sum()
            ),
            "## Архивный селектор",
            md(
                legacy.drop_duplicates(["sc", "rep"])
                .groupby(["sc", "chosen"])
                .size()
                .rename("Число генераций")
                .reset_index()
            ),
        ],
    )
    sensout = (
        sens.groupby(["key", "scale", "spec"])[["conservative", "minimal"]]
        .all()
        .groupby(level="scale")
        .sum()
        .reset_index()
    )
    document(
        "REDUCTIONS",
        [
            "# Аудит сокращений",
            "Каждая строка указывает операцию, контроль или полную таблицу. Флаги могут сочетаться. delta_H/M и границы — парные разности ARI. Доказанное ухудшение геометрического качества устанавливается при нижней блочной границе ущерба выше допуска хотя бы по одной из трёх величин. Нарушение наблюдаемой геометрии, нехватка точности и отсутствие выигрыша указаны раздельно.",
            md(
                hist[
                    [
                        "key",
                        "phase",
                        "spec",
                        "proven_quality_deterioration",
                        "proven_stability_deterioration",
                        "uncertain_stability_NI",
                        "no_confirmed_gain",
                        "geometric_breach",
                        "geometric_NI_uncertain",
                        "structural_failure",
                    ]
                ]
            ),
            "## Новый кандидат всех 12 массивов",
            md(
                real[
                    [
                        "key",
                        "phase",
                        "spec",
                        "loss99",
                        "hyper_delta",
                        "hyper_lo",
                        "multi_delta",
                        "multi_lo",
                        "geometry",
                        "minimal",
                        "conservative",
                    ]
                ]
            ),
            "## Число прошедших при изменении допусков",
            "Архивный список, обе части данных:",
            md(sensout),
            "Новый список пар, обе части данных:",
            md(rs.groupby("scale", as_index=False)[["minimal", "conservative"]].sum()),
        ],
    )
    tables = {
        "Панели": combined,
        "Выбор по панелям": panel,
        "Состав и шум": cross,
        "Пары УИК": cal,
        "Групповые веса": pd.read_csv(R / "weights.csv"),
        "Случайная перестановка": pd.read_csv(R / "concentration_null.csv"),
        "Аудит 7.0": hist,
        "Допуски 7.0": sens,
        "Новые пары": real,
        "Допуски реальных": rs,
        "Внешний отбор 12": readglob("feature_outer_*.csv"),
        "Синтетика": syn,
        "Сводка синтетики": synth_summary,
        "Архив на синтетике": legacy,
        "Проверка состава": checks,
        "Допуски синтетики": ss,
        "Внешние повторы": so,
        "Известная пара": ora,
        "Связанный повтор": split,
        "Глубина голосования": depth,
        "Модальность": pd.read_csv(R / "modality.csv"),
    }
    for sheet, file in [
        ("Разметка 29743 УИК", "development_labels"),
        ("Качество всех типов", "development_groups"),
        ("Информативность", "feature_info"),
    ]:
        tables[sheet] = pd.read_csv(R / (file + ".csv"))
    if (R / "replay11" / "01" / "outer.csv").exists():
        tables["Ростов полный повтор"] = pd.read_csv(
            R / "replay11" / "01" / "outer.csv"
        )
    with pd.ExcelWriter(ROOT / "AUDIT.xlsx", engine="xlsxwriter") as writer:
        for label, df in tables.items():
            df.to_excel(writer, sheet_name=label, index=False)
            ws = writer.sheets[label]
            ws.freeze_panes(1, 2)
            ws.autofilter(0, 0, len(df), len(df.columns) - 1)
            for i, col in enumerate(df.columns):
                ws.set_column(
                    i,
                    i,
                    min(
                        65,
                        max(
                            12,
                            len(col) + 2,
                            df[col].astype(str).map(len).quantile(0.85) + 1,
                        ),
                    ),
                )


if __name__ == "__main__":
    main()
