"""Publish the pilot as a single workbook. Only saved summaries are read."""

from pathlib import Path
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

P = Path(__file__).parent / "results"


def publish():
    book = Workbook()
    book.remove(book.active)

    def sheet(title, rows, formats={}):
        page = book.create_sheet(title)
        for row in rows:
            page.append(["NA" if pd.isna(v) else v for v in row])
        for i, col in enumerate(page.columns, 1):
            head = col[0].value
            page.column_dimensions[get_column_letter(i)].width = max(
                10, min(57, max(len(str(c.value)) for c in col) + 3)
            )
            for cell in col:
                h = cell.row == 1
                tint = (
                    "143655"
                    if h
                    else (
                        "D7EFE9"
                        if page.cell(cell.row, 2).value == "12.0-D / выход"
                        else "EEF4FA"
                        if cell.row % 2 == 0
                        else "FFFFFF"
                    )
                )
                cell.fill = PatternFill("solid", fgColor=tint)
                cell.font = Font(
                    name="Calibri", size=11, color="FFFFFF" if h else "12314B", bold=h
                )
                cell.alignment = Alignment(wrap_text=True, vertical="center")
                if not h and head in formats:
                    cell.number_format = formats[head]
        for j in range(1, page.max_row + 1):
            page.row_dimensions[j].height = 40 if title != "Чтение" else 68
        page.freeze_panes = "C2"
        page.auto_filter.ref = page.dimensions
        page.sheet_view.showGridLines = False

    a = pd.read_csv(P / "comparison.csv", dtype={"mask": str})
    heads = [
        "ID",
        "Решение",
        "Серия",
        "r",
        "k",
        "Q95, п. п.",
        "C10",
        "Худший, п. п.",
        "Силуэт",
        "U",
        "ARI H",
        "ARI M",
        "J* H",
        "J* M",
        "Потеря, п. п.",
        "Нарушения CM",
        "Точно H /12",
        "Точно M /12",
        "С заменами H /12",
        "С заменами M /12",
        "Состав по позициям",
        "Нарушения допуска",
        "Лидер r",
    ]
    fmt = {heads[k]: "0.00" for k in (5, 7, 14)}
    fmt.update({heads[k]: "0.000" for k in (8, 10, 11, 12, 13)})
    fmt.update({heads[k]: "0.00%" for k in (6, 9)})
    allrows = []
    short = []
    for _, r in a.iterrows():
        if r["mask"] == "FULL":
            parts = "Все позиции"
        else:
            parts = " | ".join(
                "+".join(str(j + 1) for j in range(14) if int(b) >> j & 1)
                for b in r["mask"].split(".")
            )
        t = [
            r.id,
            r.source,
            r.stream,
            r.dim,
            r.k,
            r.q * 100,
            r.c10,
            r.worst * 100,
            r.sil,
            r.unjustified,
            r.hyper_ari,
            r.multi_ari,
            r.hyper_J,
            r.multi_J,
            r.loss * 100,
            r.unrepaired,
            r.hyper_exact,
            r.multi_exact,
            r.hyper_either,
            r.multi_either,
            parts,
            r.failures,
            r.winner,
        ]
        allrows.append(t)
        if (
            r.source.startswith(("12.0", "Stable"))
            or r.default_a18 == True
            or (
                r.source == "Номинация"
                and r.failures in ("individual", "panel", "Q_bound,individual")
            )
        ):
            short.append(t)
    sheet("Итог", [heads] + short, fmt)
    sheet(
        "Чтение",
        [
            ["Поле", "Интерпретация"],
            [
                "Данные",
                "5 — Москва, Дума. 7 — Московская область, Дума. 19 — Волгоградская область, президент. Всего 9 154 УИК.",
            ],
            [
                "Итог",
                "Зелёные строки — возвращённый полный профиль. Для примеров показаны также отказы только по индивидуальной защите, по панели или по парной границе и индивидуальной защите.",
            ],
            [
                "Серия",
                "a18 и links — разные архивные серии по 12 H и 12 M. Парное сравнение возможно только внутри серии. NA — нет измерения. У a18 состав фиксирован, настройки перевыбираются.",
            ],
            [
                "Метрики",
                "r — независимая размерность. U — неположительный запас либо одиночка. Потеря — максимум TV по парам. J* — средний скорректированный Жаккар.",
            ],
            [
                "Частоты",
                "Появление в банке при повторной номинации из архива links. Совпадение или замена не означает прохождение защиты. Лидер r — описательное ранжирование только новых номинантов.",
            ],
            [
                "Состав",
                "Плюс объединяет доли, вертикальная черта разделяет блоки. Отсутствующие позиции исключены с сохранением исходного знаменателя.",
            ],
            [
                "Нарушения",
                "panel и candidate — диаметр выше 0,05. individual — остались нарушения CM. pair — сжата защищённая пара. Q_bound — не доказано неухудшение Q95.",
            ],
            [
                "Остальные коды",
                "cover_NI — C10, silhouette — силуэт, largest и worst — Q95 крупнейшей и худшей групп. Источники и границы выводов в REPORT.md.",
            ],
        ],
    )
    sheet("Все сравнения", [heads] + allrows, fmt)
    features = []
    rates = []
    for i in [5, 7, 19]:
        for _, v in pd.read_csv(P / str(i) / "features.csv").iterrows():
            features.append(
                [
                    i,
                    v.position,
                    v.feature,
                    v.mass,
                    v.tv_low,
                    v.tv_high,
                    v.info_low,
                    v.info_high,
                    v.closest,
                    v.min_diameter,
                ]
            )
        for v in pd.read_csv(P / str(i) / "positions.csv").itertuples(index=False):
            rates.append(list(v))
    sheet(
        "Признаки",
        [
            [
                "ID",
                "Позиция",
                "Название",
                "Доля",
                "TV min",
                "TV max",
                "Вклад min, нат",
                "Вклад max, нат",
                "Ближайшая",
                "Диаметр",
            ]
        ]
        + features,
        {
            "Доля": "0.00%",
            "TV min": "0.0000",
            "TV max": "0.0000",
            "Вклад min, нат": "0.000000",
            "Вклад max, нат": "0.000000",
            "Диаметр": "0.0000",
        },
    )
    sheet(
        "Отдельные позиции",
        [["ID", "Модель", "Правило", "r", "Позиция", "Отдельно из 12"]] + rates,
    )
    book.save(P / "Comparison.xlsx")


if __name__ == "__main__":
    publish()
