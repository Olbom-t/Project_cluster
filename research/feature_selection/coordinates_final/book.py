from aggregate import *
import xlsxwriter as xl

book = xl.Workbook(out / "Validation.xlsx", {"strings_to_urls": False})
navy = "#143452"
teal = "#00756D"


def fmt(**kwargs):
    return book.add_format(dict(font_name="Calibri", font_size=11, **kwargs))


title = fmt(bg_color=navy, font_color="white", bold=True, valign="vcenter", indent=1)
note = fmt(
    bg_color="#E7F3F4", font_color=navy, valign="vcenter", text_wrap=True, indent=1
)
head = fmt(
    bg_color=teal,
    font_color="white",
    bold=True,
    valign="vcenter",
    text_wrap=True,
    align="center",
)
link = fmt(font_color=teal, underline=1, valign="vcenter", bold=True, indent=1)
green = fmt(bg_color="#D0F2E3", font_color="#00544A", bold=True)
main = book.add_worksheet("Чтение")
main.hide_gridlines(2)
main.set_column(0, 0, 27)
main.set_column(1, 1, 95)
main.merge_range(
    "A1:B1",
    "PROJECT_CLUSTER     /     Проверка индивидуального представления УИК     •     Дума 2021",
    title,
)
main.set_row(0, 35)
for j, (key, val) in enumerate(
    [
        (
            "Объём",
            "12 массивов, 22 182 УИК, 62 исходные группы. ID 0 объединяет все УИК. В показателях расстояний каждая из 3 605 315 пар имеет равный вес.",
        ),
        (
            "Главное сравнение",
            "CV · G3 против X · X3. Охват на исходных голосах 96,31% против 96,10%. В среднем M получено 93,68% против 93,37%.",
        ),
        (
            "Код",
            "X3 — три оси региона. G3 — номер макрогруппы и до трёх её осей. M0 — только метка и средний профиль. Для всех кодов составы закреплены.",
        ),
        (
            "Режим",
            "X — без дерева. CV — дерево обучено без проверяемой части. FIX — исходная метка закреплена. REFIT — дерево перестроено по всем изменённым голосам.",
        ),
        (
            "Проверка",
            "Средние, базисы и декодеры всегда оценены без проверяемой части. O — исходные голоса. Для H и M показаны средние четырёх оценок и отдельные повторы.",
        ),
        (
            "Единицы",
            "Ошибки и смещения в п. п., охваты в %. Смещение равно восстановленному минус исходное. ρ, ARI и J* в единицах. Пустая ячейка означает неприменимость.",
        ),
        (
            "Граница вывода",
            "Охват при 10 п. п. — доля индивидуальных ошибок в допуске. Групповой C10 и надёжность метки оцениваются отдельно. Независимых новых кампаний нет.",
        ),
    ],
    1,
):
    main.write(j, 0, key, title)
    main.write(j, 1, val, note)
    main.set_row(j, 38)
main.merge_range(
    "A9:B9", "Листы книги     /     Нажмите на название, чтобы перейти", title
)
main.set_row(8, 26)
labels = dict(
    id="ID",
    region="Регион",
    n="УИК",
    state="Режим",
    tag="Код",
    model="Вход",
    rep="Повтор",
    mae="Средняя ошибка",
    median="Медиана",
    q95="Q95 ошибки",
    c2="≤ 2 п. п.",
    c5="≤ 5 п. п.",
    c10="≤ 10 п. п.",
    c15="≤ 15 п. п.",
    hit="УИК ≤ 10",
    pairs="Пар",
    pairMAE="Ошибка пар",
    bias="Смещение пар",
    drift="Сдвиг профиля",
    worst="Мин. ≤ 10",
    passnum="Успешных входов",
    orig="Исходные",
    H="Среднее H",
    minH="Мин. H",
    M="Среднее M",
    minM="Мин. M",
    passes="Успех из 8",
    success="O, H, M ≥ 95%",
    axis="Ось",
    cos="Модуль cos",
    aligned="Сопоставимо",
    overlap="Подпростр.",
    scoreR="ρ координаты",
    scoreMAE="Ошибка координаты",
    k0="k исход.",
    k="k",
    ari="ARI",
    J="J*",
    same="Та же группа",
    r="Ранг входа",
    blocks="Номера партий в блоках",
    bits="Бит метки",
    X3="Парам. X3",
    M0="Парам. M0",
    G3="Парам. G3",
    rank3="Групп с 3 осями",
    avgd="Среднее осей G3",
    pos="№",
    party="Партия",
    source="Источник",
    seed="Семя",
)
pp = ["mae", "median", "q95", "bias", "pairMAE", "drift"]
pct = "c2 c5 c10 c15 worst orig H minH M minM same aligned".split()
intcols = "id n rep pairs passnum passes axis bits X3 M0 G3 rank3 pos seed r".split()
width = dict(
    region=26,
    party=30,
    blocks=52,
    id=7,
    tag=9,
    state=11,
    n=11,
    model=9,
    rep=10,
    seed=17,
    source=19,
)
styles = {}


def style(num, band):
    if (num, band) not in styles:
        styles[num, band] = fmt(
            num_format=num,
            bg_color=["#FFFFFF", "#EFF5F9", "#DDE9F2"][band],
            font_color=navy,
            valign="vcenter",
            bold=bool(band == 2),
        )
    return styles[num, band]


def tab(label, key, desc):
    df = read(key)
    if "region" not in df:
        df.insert(1, "region", df.id.map(reg))
    part = key.startswith("party")
    if "tag" in df:
        df = df.sort_values(
            ["id", "tag", "state"]
            + (["pos"] if part else [])
            + (["model"] if "model" in df else [])
            + (["rep"] if "rep" in df else [])
            + (["axis"] if "axis" in df else [])
        )
    j = len(book.worksheets()) + 8
    main.write_url(j, 0, "internal:'" + label + "'!A1", link, label)
    main.write(j, 1, desc, note)
    main.set_row(j, 32)
    ws = book.add_worksheet(label)
    ws.hide_gridlines(2)
    ws.set_zoom(88)
    ws.set_tab_color(teal if j < 14 else navy)
    ws.write_url("A1", "internal:'Чтение'!A1", link, "←")
    ws.merge_range(0, 1, 0, len(df.columns) - 1, label + "     /     " + desc, title)
    ws.set_row(0, 30)
    ws.freeze_panes(2, 3)
    ws.autofilter(1, 0, len(df) + 1, len(df.columns) - 1)
    ws.set_row(1, 38)
    for col, k in enumerate(df):
        ws.set_column(col, col, width.get(k, 15))
        text = labels[k] if not (part and k == "bias") else "Смещение доли"
        if key == "effects" and k in pp + pct:
            text = "Δ " + text
        ws.write(1, col, text, head)
        num = (
            "0.00"
            if k in pp
            else "0.00%"
            if k in pct
            else "0"
            if k in intcols
            else "0.0000"
            if k == "scoreMAE"
            else "0.000"
            if k not in ["k", "k0", "hit"]
            else "0.00"
        )
        if key == "effects" and k in pct:
            num = "0.000"
        if k in pp or (key == "effects" and k in pct):
            df[k] *= 100
        if key in ["target", "means"] and k in [
            "orig",
            "H",
            "minH",
            "M",
            "minM",
            "worst",
            "c10",
        ]:
            ws.conditional_format(
                2,
                col,
                len(df) + 1,
                col,
                dict(type="cell", criteria=">=", value=0.95, format=green),
            )
        for l, (v, i) in enumerate(zip(df[k], df.id), 2):
            ws.write(
                l, col, None if pd.isna(v) else v, style(num, 2 if i == 0 else l % 2)
            )
    ws.set_landscape()
    ws.fit_to_pages(1, 0)
    ws.repeat_rows(0, 1)


for spec in [
    (
        "Цель",
        "target",
        "Охват ≤10 п. п. Зелёный от 95%. Успех требует достижения порога на O и в обоих средних. У REFIT исходная точка совпадает с FIX.",
    ),
    (
        "Эффект",
        "effects",
        "G3 в CV минус X3. Все разности в п. п. Для ошибок предпочтительно снижение, для охвата рост.",
    ),
    (
        "Качество",
        "means",
        "Показатели на O и по моделям. Медиана и Q95 для H/M усреднены по четырём повторам. Сдвиг отсчитывается от исходного прогноза.",
    ),
    (
        "Размерность",
        "config",
        "Ранг входа для X3 и G3. У M0 и G3 хранится номер группы. Число параметров относится к восстановлению, без обучения и маршрутизации.",
    ),
    (
        "Партии",
        "party_means",
        "Ошибки и смещения долей партий в п. п. Для H/M усреднены четыре результата.",
    ),
    (
        "Группы",
        "macro_means",
        "Полное перестроение дерева. Итог по 12 регионам равновесный. Сопоставление меток по Жаккару один к одному.",
    ),
    (
        "Координаты",
        "axis_means",
        "Корреляции после согласования знака. Для оси d перекрытие подпространств относится к первым d осям.",
    ),
    (
        "Все повторы",
        "metrics",
        "Все метрики по входам. Ноль в номере повтора обозначает исходные голоса.",
    ),
    (
        "Повторы осей",
        "axes",
        "Направления сравниваются внутри сопоставленных групп. Ошибка координаты дана в исходной шкале оси.",
    ),
    (
        "Повторы дерева",
        "macro",
        "ARI и J* на всех УИК для исходного и повторно построенного дерева.",
    ),
    (
        "Повторы партий",
        "party",
        "Отклонения от наблюдаемой доли каждой партии на соответствующем входе.",
    ),
    (
        "Входы",
        "plan",
        "На входе Coordinates воспроизведены прежние контрольные данные G3. New — отдельное новое возмущение.",
    ),
]:
    tab(*spec)
book.close()
