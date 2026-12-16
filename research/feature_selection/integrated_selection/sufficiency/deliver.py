"""Publish paired comparisons and check the early stopping condition without rerunning any fit."""

from suff import P, R, PILOT, OUT, pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
from hashlib import sha256


def sheet(book, title, header, rows):
    ws = book.create_sheet(title)
    ws.append(header)
    for r in rows:
        ws.append(["NA" if pd.isna(x) else x for x in r])
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = ws.dimensions
    ws.sheet_view.showGridLines = False
    for j, col in enumerate(ws.columns, 1):
        ws.column_dimensions[get_column_letter(j)].width = min(
            52,
            max(
                11,
                max(len(str(c.value)) if isinstance(c.value, str) else 10 for c in col)
                + 2,
            ),
        )
        for c in col:
            top = c.row == 1
            c.fill = PatternFill(
                "solid",
                fgColor="18395A" if top else "E4F3F4" if c.row % 2 == 0 else "F5F8FC",
            )
            c.font = Font(
                name="Calibri", size=11, color="FFFFFF" if top else "172E40", bold=top
            )
            c.alignment = Alignment(wrap_text=True, vertical="center")
            if isinstance(c.value, float):
                c.number_format = "0.0000"
    for k in range(1, ws.max_row + 1):
        ws.row_dimensions[k].height = 40


def publish():
    assert (
        sha256((P / "METHOD.md").read_bytes()).hexdigest()
        == (P / "SHA256SUMS").read_text().split()[0]
    )
    native = pd.read_csv(R / "native.csv", dtype={"mask": str})
    assert (native.cm == native.strong + native.small + native.uncertain).all()
    results = pd.read_csv(R / "replays.csv", dtype={"mask": str})
    assert results.seed.nunique() == 48 and len(results) == 144
    assert (results.cm == results.strong + results.uncertain + results.small).all()
    hist = pd.read_csv(OUT / "comparison.csv", dtype={"mask": str})
    summary = pd.read_csv(R / "stability.csv")
    ctrl = pd.read_csv(R / "absolute.csv")
    book = Workbook()
    book.remove(book.active)
    comparison = []
    decisions = []
    freq = []
    for i in PILOT:
        nom = native[(native.id == i) & native.anchor].iloc[0]
        lead = native[(native.id == i) & native.leader].iloc[0]
        a = summary[(summary.id == i) & (summary.arm == "leader")].sort_values("model")
        assert len(a) == 2 and (a.N == 4).all()
        remaining = 16 - a.N + a.effect
        verdict = (
            "native rejection"
            if not lead.ok
            else "functional futility"
            if remaining.min() < 15
            else "pending confirmation"
        )
        if verdict == "pending confirmation":
            raise ValueError(
                "The early stopping rule does not settle this case. Full CM confirmation is required."
            )
        decisions.append(
            dict(
                id=i,
                mask="FULL",
                reason=verdict,
                max_H=int(remaining.iloc[0]),
                max_M=int(remaining.iloc[1]),
            )
        )
        for _, v in a.iterrows():
            freq.append(
                [
                    i,
                    v.model,
                    int(v.N),
                    int(v.nominated),
                    int(v.exact),
                    int(v.structural),
                    int(v.passes),
                    int(v.effect),
                    int(16 - v.N + v.effect),
                ]
            )
        k = int(pd.read_csv(OUT / str(i) / "control.csv").k.iloc[0])
        base = hist[(hist.id == i) & (hist.source == "12.0-D")].iloc[0]

        def add(source, row, tag, arm=None, fixed=False):
            if arm:
                stats = summary[
                    (summary.id == i) & (summary.arm == arm) & (summary.fixed == fixed)
                ].sort_values("model")
                scores = [*stats.ari, *stats.J]
            else:
                scores = [row.hyper_ari, row.multi_ari, row.hyper_J, row.multi_J]
            comparison.append(
                [
                    i,
                    source,
                    tag,
                    k,
                    row["dim"],
                    row.q * 100,
                    row.c10 * 100,
                    row.worst * 100,
                    row.sil,
                    row.unjustified * 100,
                    *scores,
                    row["mask"],
                ]
            )

        for fixed in [False, True] if i == 19 else [False]:
            stream = "Фикс. 12+12" if fixed else "Перевыбор 4+4"
            add("Полная 12.0-D", base, stream, "y", fixed)
            add("Исходный кандидат", nom, stream, "anchor", fixed)
            if not fixed:
                add("Лидер без гарантии допуска", lead, stream, "leader")
                add(
                    "Локальный выбор с возвратом",
                    lead if lead.ok else base,
                    stream,
                    "output",
                )
        add("Полная 12.0-D", base, "Архив a18")
        add(
            "a18d560b",
            hist[(hist.id == i) & (hist.default_a18 == True)].iloc[0],
            "Архив a18",
        )
        add(
            "Integrated_selection = контроль",
            hist[(hist.id == i) & (hist.source == "12.0-D / выход")].iloc[0],
            "Архив links",
        )
    pd.DataFrame(decisions).to_csv(R / "decision.csv", index=False)
    sheet(
        book,
        "Сравнение",
        [
            "ID",
            "Вариант",
            "Серия",
            "k исходное",
            "r",
            "Q95 п. п.",
            "C10 %",
            "Худший п. п.",
            "Силуэт",
            "U %",
            "ARI H",
            "ARI M",
            "J* H",
            "J* M",
            "Маска",
        ],
        comparison,
    )
    sheet(
        book,
        "Возврат",
        [
            "ID",
            "Модель",
            "Всего",
            "В банке",
            "Точно",
            "Структура",
            "Прошли",
            "Эффект",
            "Потолок из 16",
        ],
        freq,
    )
    sheet(
        book,
        "Исходные составы",
        [
            "ID",
            "Позиции",
            "Якорь",
            "r",
            "Q95 п. п.",
            "C10 %",
            "Худший п. п.",
            "Силуэт",
            "U %",
            "Диаметр",
            "Потеря TV п. п.",
            "CM",
            "Существенно",
            "Неопределённо",
            "Мало",
            "Рост за малый допуск",
            "Рост >5 п. п.",
            "Условия отказа",
        ],
        [
            [
                v.id,
                v.blocks,
                v.anchor,
                v.dim,
                100 * v.q,
                100 * v.c10,
                100 * v.worst,
                v.sil,
                v.unjustified * 100,
                v.diameter,
                v.loss * 100,
                v.cm,
                v.strong,
                v.uncertain,
                v.small,
                v.harm,
                v.hard,
                v.failed,
            ]
            for v in native.itertuples()
        ],
    )
    sheet(
        book,
        "Позиции",
        [
            "ID",
            "Модель",
            "Вариант",
            "Позиция",
            "Оставлена",
            "В блоке",
            "Исключена",
            "Всего",
        ],
        [
            [v.id, v.model, v.arm, v.position, v.alone, v.merged, v.omitted, v.N]
            for v in pd.read_csv(R / "positions.csv").itertuples()
        ],
    )
    sheet(
        book,
        "Надёжность",
        ["ID", "Фикс.", "Вариант", "Всего", "Совместно", "Доля %"],
        [
            [v.id, v.fixed, v.arm, v.n, v.joint, v.joint_share * 100]
            for v in ctrl.itertuples()
        ],
    )
    sheet(
        book,
        "Парные разности",
        [
            "ID",
            "Фикс.",
            "Модель",
            "Вариант",
            "Метрика",
            "Разность",
            "Низ 95%",
            "Верх 95%",
        ],
        pd.read_csv(R / "paired.csv").itertuples(index=False, name=None),
    )
    sheet(
        book,
        "Обозначения",
        ["Поле", "Интерпретация"],
        [
            [
                "Сравнение",
                "Форма исходного разбиения. Устойчивость дана в своей серии. Только внутри серии сравнения парные.",
            ],
            [
                "Якорь / anchor",
                "Исходный состав, даже если на повторе он отсутствовал в банке.",
            ],
            [
                "leader / output",
                "Лидер бюджета / выбор с откатом при отказе. y — полный контроль.",
            ],
            [
                "Возврат",
                "Структура сравнивает два состава на одном повторе. Для эффекта оба должны пройти допуск.",
            ],
            [
                "Маска",
                "Бит j−1 обозначает позицию j. Точка отделяет блоки. FULL — все позиции.",
            ],
            [
                "Интервалы",
                "Разность с контролем на том же входе. Шкала долей 0–1. Интервалы описательные.",
            ],
            [
                "CM",
                "Три класса отражают анализ исходных флагов. Два столбца роста охватывают все УИК.",
            ],
        ],
    )
    book.save(R / "Sufficiency.xlsx")


if __name__ == "__main__":
    publish()
