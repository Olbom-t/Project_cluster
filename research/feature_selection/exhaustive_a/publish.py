from inputs import HERE, AREA, IDS, real_dir, pd
from zipfile import ZipFile


def read(name):
    return pd.read_csv(HERE / (name + ".csv"), dtype={"s": str})


def main():
    s = read("summary").set_index("id")
    basis, frontier, replays, coverage = map(
        read, ["basis", "frontier", "replays", "coverage"]
    )
    camps = pd.read_csv(AREA / "type_definition/SPLIT.csv").set_index("ID")
    labels = []
    for i in IDS:
        s.loc[i, "campaign"] = (
            camps.loc[i, "name"]
            .replace("_дума.csv", " · Дума")
            .replace("_президент.csv", " · президент")
        )
        w = basis[(basis.id == i) & basis.attains_min]
        s.loc[i, "best_possible_loss"] = w.iloc[0].loss
        prior = coverage[coverage.id == i].previous_A.sum()
        s.loc[i, "previous_A"] = int(prior)
        s.loc[i, "outside_previous_A"] = int(s.loc[i, "family"] - prior)
        dec = (
            pd.read_csv(real_dir(i) / f"decisions/{i:02}.csv")
            .query("mode=='default'")
            .iloc[0]
        )
        for field in ("alg", "k", "q", "c10", "sil"):
            s.loc[i, field] = dec[field]
        for m, g in replays[replays.id == i].groupby("model"):
            s.loc[i, "ARI_" + m] = g.ARI.mean()
            s.loc[i, "full_selections_" + m] = int(g.same_as_native.sum())
        l = pd.read_csv(real_dir(i) / f"labels/{i:02}.csv", dtype={"uik": str})[
            ["source_line", "uik", "full"]
        ].assign(id=i)
        assert (
            len(l) == s.loc[i, "n"] and l.full.notna().all() and l.source_line.is_unique
        )
        labels.append(l)
    s = s.astype(
        {
            c: int
            for c in [
                "k",
                "previous_A",
                "outside_previous_A",
                "full_selections_hyper",
                "full_selections_multi",
            ]
        }
    )
    s.to_csv(HERE / "comparison.csv")
    desc = pd.DataFrame(
        [
            (
                "Масштаб",
                "Потери, Q95, C10 и силуэт в числовых листах указаны на шкале 0–1.",
            ),
            (
                "Маски s",
                "Целые числа через точку задают непересекающиеся блоки. Бит 2^(j−1) соответствует исходной позиции j. Отсутствующий бит — исключение. Имена в листе «Признаки».",
            ),
            (
                "Прежний список А",
                "Все строгие сокращения, для которых геометрический фильтр замороженного А проверял решение на исходных голосах. Для конкретного файла точное дополнение этого списка в исследованном семействе раньше не проверялось этим фильтром.",
            ),
            (
                "Покрытие",
                "closed — полная композиция из блоков, direct — неполная проекция на отдельные доли, mixed — неполная проекция, содержащая укрупнённый блок.",
            ),
            (
                "Обход",
                "Для tv_ok=True приведён точный максимум. Иначе дана потеря на конкретной паре, доказывающая отказ всей ветви. Две промежуточные успешные проекции сохраняют исходную размерность.",
            ),
            (
                "Сертификаты",
                "Одна строка на простейшее строгое сокращение. numerator/denominator — потеря на указанной паре. exact_max=True означает проверенный максимум, иначе число служит нижней границей. attains_min=True — достигнутая минимальная максимальная потеря среди этих элементарных операций.",
            ),
            (
                "Устойчивость",
                "320 повторных исчерпывающих поисков. ARI, J и weak полного профиля при перевыборе структуры взяты из тех же реализаций 12.0-D. При единственном полном представлении они одновременно описывают итог исчерпывающей процедуры.",
            ),
            (
                "Метки",
                "Для каждой УИК приведена её основная метка full из 12.0-D, ключ записи — id и source_line.",
            ),
        ],
        columns=["Поле", "Смысл"],
    )
    sheets = {
        "Пояснения": desc,
        "Сводка": s.reset_index(),
        "Покрытие": coverage,
        "Прежний список А": read("previous_A"),
        "Обход": frontier,
        "Обход и архив": read("frontier_history"),
        "Сертификаты": basis,
        "Сокращения TV до 2 пп": read("solutions"),
        "Признаки": read("features"),
        "Повторы": replays,
        "Метки": pd.concat(labels),
    }
    with pd.ExcelWriter(HERE / "GA1.xlsx", engine="xlsxwriter") as w:
        for name, tab in sheets.items():
            tab.to_excel(w, sheet_name=name, index=False)
            sh = w.sheets[name]
            sh.freeze_panes(1, 1)
            sh.set_column(0, len(tab.columns) - 1, 18)
            if name == "Пояснения":
                sh.set_column(1, 1, 125)
            if len(tab):
                sh.autofilter(0, 0, len(tab), len(tab.columns) - 1)
    with ZipFile(HERE / "GA1.xlsx") as z:
        assert z.testzip() is None
    lines = []
    for i, r in s.iterrows():
        lines.append(
            f"| {i} | {r.campaign} | {r.n} | {r.previous_A} | {r.min_dim} | {100 * r.best_possible_loss:.4f} | {r.k} | {100 * r.q:.2f} | {100 * r.c10:.1f} | {r.ARI_hyper:.3f} / {r.ARI_multi:.3f} |".replace(
                ".", ","
            )
        )
    text = (
        (HERE / "report_template.md")
        .read_text()
        .replace("TABLE_ROWS", "\n".join(lines))
    )
    (HERE / "REPORT.md").write_text(text)


if __name__ == "__main__":
    main()
