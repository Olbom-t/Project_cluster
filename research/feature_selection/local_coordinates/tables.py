from audit import *
import xlsxwriter


def read(n):
    return pd.read_csv(R / (n + ".csv"))


def merge():
    u = pd.read_csv(R / "oof_errors.csv.gz")
    data = read("metrics")
    screen = read("screen")
    st = read("stability")
    trials = read("trials")
    ext = read("extra")
    out = []
    region = []
    for stage, part in u.groupby("stage"):
        for tag in tags:
            if part[tag].isna().all():
                continue
            v = part[tag].values
            out.append(
                dict(
                    stage=stage,
                    tag=tag,
                    n=len(v),
                    **summary(v),
                    num10=(v <= 0.1 + 1e-12).sum(),
                )
            )
    pd.DataFrame(out).to_csv(R / "pooled.csv", index=False)
    native = data.query("stage=='labels'").set_index(["id", "tag"])
    for i in ids:
        z = screen[screen.id == i].set_index("mode")
        b = base.loc[i, 4]
        one = native.loc[i]
        t = st.query("phase=='fresh' and id==@i and tag!='M0'").set_index(
            ["state", "model"]
        )
        row = dict(id=i, region=b.region, n=b.n, k=b.k, r=int(b.r), blocks=b.blocks)
        for tag in ["M0", "G1", "G2", "G3", "A3", "F3", "D", "D+"]:
            row["hit" + tag] = one.loc[tag].c10
        row.update(
            treeG3=data.query("stage=='tree' and tag=='G3' and id==@i").c10.iloc[0],
            minimum=z.loc["G", "both10"],
            minA=z.loc["A", "both10"],
            minF=z.loc["F", "both10"],
            err=one.loc["G3"].mae,
            q95=one.loc["G3"].q95,
            goal5=one.loc["G3"].c5,
            cluster_q=b.q,
            rel=b.reliable,
        )
        if not t.empty:
            for m in "HM":
                row["fresh" + m] = t.loc["rebuild", m].c10
                row["blind" + m] = t.loc["blind", m].c10
            row["success"] = int(min(row["freshH"], row["freshM"]) >= 0.95)
            row["low"] = trials.query(
                "id==@i and state=='rebuild' and phase=='fresh' and tag!='M0'"
            ).c10.min()
        ex = ext.query("id==@i and pos>0")
        positions = ex.groupby("fold").pos.nunique().reindex(range(8), fill_value=0)
        row.update(
            extra=", ".join(map(str, sorted(ex.pos.unique()))),
            maxA=min(13, row["r"] + positions.max()),
            avgA=np.minimum(13, row["r"] + positions).mean(),
        )
        region.append(row)
    pd.DataFrame(region).to_csv(R / "regional.csv", index=False)
    gr = read("groups")
    c = gr.query("tag=='G3'").copy()
    old = pd.read_csv(ROOT.parent / "local_a18/results/structure.csv")
    width = pd.read_csv(ROOT.parent / "hellinger_width/results/groups.csv")
    r = c.merge(old[["id", "g", "cos1M", "loss_share"]], on=["id", "g"]).merge(
        width[["id", "g", "r_mean", "pair_q95"]], on=["id", "g"]
    )
    r["r_mean"] /= 100
    r["pair_q95"] /= 100
    r.to_csv(R / "parents.csv", index=False)
    fresh = st.query("phase=='fresh' and tag!='M0'").copy()
    fresh.to_csv(R / "fresh.csv", index=False)
    st.groupby(["phase", "state", "tag", "model"]).mean(numeric_only=True).drop(
        columns=["id"]
    ).reset_index().to_csv(R / "averages.csv", index=False)
    data.groupby(["stage", "tag"], sort=False).mean(numeric_only=True).drop(
        columns=["id", "n"]
    ).reset_index().to_csv(R / "regions_mean.csv", index=False)
    return pd.DataFrame(region)


spec = [
    (
        "Регионы",
        "regional",
        "Охват при 10 п. п. для всех представлений. Минимум — первое d с охватом ≥95% в обеих проверках. В правой части — свежие повторы.",
    ),
    (
        "Все УИК",
        "pooled",
        "Каждая УИК имеет единичный вес. Сопоставлять варианты 12.0-D с расчётом при архивных метках.",
    ),
    (
        "Средние",
        "regions_mean",
        "Каждый регион имеет одинаковый вес. Парные оценки — все пары в одной проверяемой части. Средние квантилей отличаются от квантиля всей базы.",
    ),
    (
        "Ошибки",
        "metrics",
        "Точность по каждому массиву, составу и размерности. Расстояния в п. п. TV. Ранг входа указан отдельно от числа координат.",
    ),
    (
        "Свежие H и M",
        "fresh",
        "По 4 повтора модели для 7 выбранных G. Разделены фиксированные метки, повторное дерево и проверка дерева вне обучения.",
    ),
    (
        "Устойчивость",
        "stability",
        "По 4 повтора на строку. Косинус и корреляция относятся к последней добавленной оси. Сдвиг профиля включает все УИК.",
    ),
    (
        "Повторы",
        "trials",
        "Общие для вариантов голоса. Оценка по полному TV текущего входа, сдвиг — к исходному прогнозу.",
    ),
    (
        "Партии",
        "parties",
        "Средняя абсолютная ошибка, смещение и Q95 абсолютной ошибки доли каждой позиции. Все показатели доли партии в п. п.",
    ),
    (
        "62 группы",
        "parents",
        "Сопоставление G3 с архивной шириной Hellinger_width и устойчивостью оси полного профиля Local_a18. Исходные группы сохранены.",
    ),
    (
        "По группам",
        "groups",
        "В разрезе исходных макрогрупп. Для D и D+ ошибки УИК также сгруппированы по архивным макрогруппам дерева.",
    ),
    (
        "Размерность",
        "screen",
        "Минимальное d среди 1–3. NA означает, что порог не достигнут, либо дополнительная проверка не назначена.",
    ),
    (
        "Доп. позиция",
        "extra",
        "Диагностика A. По одному кандидату внутри каждой обучающей группы. 0 — дополнительная позиция не выбрана.",
    ),
    (
        "Сводка H и M",
        "averages",
        "Средние по регионам отдельно для каждой модели. Свежие серии включают только прошедшие первичный отбор регионы для данного d.",
    ),
]
L = {}


def names(keys, txt):
    a = keys.split()
    b = txt.split("|")
    assert len(a) == len(b), (a, b)
    L.update(zip(a, b))


names(
    "id region n g k r blocks tag d used all_axes inrank maxrank missing stage mode",
    "ID|Регион|УИК|Макрогруппа|Групп|Ранг G|Глобальные блоки|Код|Число осей|Доступно осей, среднее|Все оси доступны|Ранг входа, среднее|Ранг входа, макс.|Нет обуч. группы, УИК|Проверка|Вход",
)
names(
    "mae median q95 c2 c5 c10 c15 pairs true restored bias pairMAE pair95 corr p2 p5 num10",
    "MAE|Медиана|Q95 ошибки|Ошибка ≤ 2|Ошибка ≤ 5|Ошибка ≤ 10|Ошибка ≤ 15|Пар|TV пар, факт|TV пар, прогноз|Смещение|MAE пар|Q95 ошибки пар|Корр. TV пар|Пар с ошибкой ≤ 2|Пар с ошибкой ≤ 5|УИК ≤ 10",
)
names(
    "phase state model rep seed ari J same drift drift95 vs_initial aligned cos overlap scoreR scoreMAE",
    "Серия|Метки|Модель|Повтор|Семя|ARI|J*|Сохранили группу|Сдвиг профиля|Q95 сдвига|К исходным голосам|Сопоставлены|Косинус|Общее подпространство|Корр. координат|MAE координат",
)
names(
    "pos party mass cos1M loss_share r_mean pair_q95 fold",
    "Позиция|Партия|Доля, п. п.|ПК1 M, архив|Потеря I, архив|Радиус MAE, архив|Q95 пар, архив|Часть",
)
names(
    "treeG3 minimum minA minF err goal5 cluster_q rel freshH freshM blindH blindM success low extra maxA avgA fresh",
    "G3 вне обучения|Мин. d G|Мин. d A|Мин. d F|G3 MAE|G3 ≤5|Q95 пар макро|Надёжные метки|Свежие H|Свежие M|Вне обуч. H|Вне обуч. M|Обе ≥95%|Мин. 8 повторов|Номера A|Ранг A вместе, макс.|Ранг A вместе, сред.|d для проверки",
)
for tag in tags:
    L["hit" + tag] = tag + " ≤10"
for a, b in [("labels", "Заданные"), ("tree", "Вне обуч."), ("both", "Обе проверки")]:
    for v in ["5", "10"]:
        L[a + v] = b + " ≤" + v
L["rank_G"] = "Ранг G"
trans = {
    "stage": {"tree": "Вне обучения", "labels": "Заданные метки"},
    "phase": {"archive": "Архив", "fresh": "Свежие"},
    "state": {"fixed": "Фиксация", "rebuild": "Перестроение", "blind": "Вне обучения"},
}
pct = set(
    "all_axes c2 c5 c10 c15 p2 p5 same aligned loss_share treeG3 goal5 rel freshH freshM blindH blindM low".split()
)
points = set(
    "mae median q95 true restored bias pairMAE pair95 drift drift95 vs_initial scoreMAE mass r_mean pair_q95 err cluster_q".split()
)


def workbook():
    w = xlsxwriter.Workbook(str(R / "Coordinates.xlsx"), {"strings_to_urls": False})
    navy = "#173951"
    teal = "#086F67"

    def fmt(**p):
        return w.add_format(
            dict(font_name="Calibri", font_size=10, valign="vcenter") | p
        )

    hdr = fmt(
        bg_color=teal, font_color="white", bold=True, text_wrap=True, align="center"
    )
    title = fmt(bg_color=navy, font_color="white", bold=True, font_size=15, indent=1)
    sub = fmt(bg_color="#E3F2EF", font_color=navy, indent=1, text_wrap=True)
    link = fmt(font_color=teal, bold=True, underline=1)
    body = fmt(text_wrap=True, bg_color="#EDF4F7", font_color=navy, indent=1)
    styles = {
        (j, t): fmt(
            bg_color=["#FFFFFF", "#EFF4F7"][j],
            font_color=teal if t == "%" else navy,
            num_format=v,
        )
        for t, v in {"%": "0.000%", "p": "0.000", "d": "0.0000", "i": "General"}.items()
        for j in [0, 1]
    }
    sheet = w.add_worksheet("Итог")
    sheet.set_column(0, 0, 23)
    sheet.set_column(1, 1, 112)
    sheet.hide_gridlines(2)
    sheet.merge_range(
        "A1:B1",
        "Непрерывные координаты   /   12 думских массивов   •   22 182 УИК   •   62 группы",
        title,
    )
    sheet.set_row(0, 33)
    for i, (l, r) in enumerate(
        [
            (
                "Результат",
                "G3 представляет 96,34% УИК в пределах 10 п. п. по всей базе при заданных метках. В обеих проверках минимум найден для 7 регионов. В свежих H и M порог сохранился у 4 из 7.",
            ),
            (
                "Вход и код",
                "M0 — только средний профиль. G — заданные блоки. A — до одной дополнительной позиции. F — все 14 долей. Цифра задаёт максимум непрерывных координат помимо номера группы.",
            ),
            (
                "Контроли",
                "D и D+ — групповые средние по архивным разметкам 12.0-D и 12.0-D + a18. Число групп различается. У контролей нет индивидуальных координат.",
            ),
            (
                "Проверка",
                "В обоих расчётах проверяемые УИК исключены при обучении профиля и координат. «Вне обучения» дополнительно исключает их из построения дерева. Глобальный состав закреплён.",
            ),
            (
                "Интерпретация",
                "Охват означает долю УИК в пределах ошибки восстановления, не защищённый C10 по парам. Расстояния и ошибки даны в п. п. NA — оценка недоступна или неприменима.",
            ),
        ],
        1,
    ):
        sheet.write(i, 0, l, hdr)
        sheet.write(i, 1, r, body)
        sheet.set_row(i, 32)
    for ix, (name, key, desc) in enumerate(spec, 6):
        sheet.write_url(ix, 0, "internal:'" + name + "'!A1", link, name)
        sheet.write(ix, 1, desc, body)
        sheet.set_row(ix, 30)
        sh = w.add_worksheet(name)
        sh.set_zoom(85)
        sh.hide_gridlines(2)
        sh.set_tab_color(teal)
        sh.set_row(0, 30)
        sh.set_row(1, 34)
        sh.set_row(2, 44)
        data = read(key)
        for col, table in trans.items():
            if col in data:
                data[col] = data[col].map(table)
        if key == "regional":
            data = data[[c for c in data if c != "blocks"] + ["blocks"]]
        sh.merge_range(
            0,
            0,
            0,
            min(8, len(data.columns) - 1),
            name + "   /   " + str(len(data)) + " строк",
            title,
        )
        sh.merge_range(1, 0, 1, min(11, len(data.columns) - 1), desc, sub)
        sh.freeze_panes(3, 2 if key != "metrics" else 4)
        sh.autofilter(2, 0, len(data) + 2, len(data.columns) - 1)
        for j, k in enumerate(data):
            lab = L[k]
            sh.write(2, j, lab, hdr)
            sh.set_column(
                j,
                j,
                {
                    "id": 7,
                    "tag": 9,
                    "region": 24,
                    "party": 70,
                    "stage": 21,
                    "state": 20,
                    "blocks": 68,
                    "extra": 30,
                    "seed": 15,
                }.get(k, max(12, min(18, len(lab) * 0.8 + 3))),
            )
        for i, row in enumerate(data.itertuples(index=False, name=None), 3):
            for j, (k, val) in enumerate(zip(data, row)):
                typ = (
                    "%"
                    if k in pct or k.startswith("hit")
                    else "p"
                    if k in points
                    else "d"
                )
                if pd.isna(val):
                    val = "NA"
                    typ = "i"
                elif typ == "p":
                    val *= 100
                elif typ == "d" and (isinstance(val, str) or float(val).is_integer()):
                    typ = "i"
                sh.write(i, j, val, styles[i % 2, typ])
    w.close()


if __name__ == "__main__":
    a = merge()
    workbook()
    print(
        a[
            [
                "id",
                "k",
                "r",
                "hitG3",
                "treeG3",
                "minimum",
                "minA",
                "minF",
                "maxA",
                "extra",
                "success",
            ]
        ]
        .round(5)
        .to_string(index=False)
    )
