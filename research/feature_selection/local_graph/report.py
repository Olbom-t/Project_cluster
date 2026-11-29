from analysis import *
from regional import more
from persistence import diagnose
from challenge import one as control
from scipy.stats import binomtest
from openpyxl import load_workbook
import hashlib, shutil, zipfile
from concurrent.futures import ProcessPoolExecutor

SC = [
    "Точная избыточность",
    "Почти пропорциональный блок",
    "Шумовой малый блок",
    "Слабые подтипы",
    "Редкие подтипы",
    "Перекрёстные оси",
    "Непрерывный градиент",
    "Неравные типы",
    "Вложенные типы",
]


def frames(folder):
    return pd.concat(
        [
            read(path).assign(file=int(path.stem))
            for path in sorted(folder.glob("*.csv"))
        ],
        ignore_index=True,
    )


def brief(i):
    f, c, names, _, _ = dataset(i)
    a, order = old.canonical(c, names)
    n = len(f)
    lab = read(N / "labels" / f"{i}.csv")
    v = read(N / "summary" / f"{i}.csv")
    assert (
        len(lab) == n and (lab.source_line.to_numpy() == f.source_line.to_numpy()).all()
    )
    mat = old.exact_matrix(a, old.atom(len(names)))
    o = old.order_matrix(mat)
    cache = {}
    rows = []
    for r in v.itertuples():
        ky = (r.s, r.alg, int(r.k))
        if ky not in cache:
            bits = old.backmap(old.spec(r.s), order)
            y = old.fit(
                mat if bits == old.atom(len(names)) else old.exact_matrix(a, bits),
                (r.alg, int(r.k)),
            )[0]
            g = old.geometry(o, y, int(r.k), True)
            cache[ky] = (
                y,
                {
                    name: g[name]
                    for name in (
                        "median",
                        "q90",
                        "q",
                        "c5",
                        "c10",
                        "c15",
                        "c20",
                        "big",
                        "bigq",
                        "worst",
                    )
                },
            )
        yy, g = cache[ky]
        assert np.isclose(g["q"], r.q) and np.isclose(g["c10"], r.c10)
        if r.arm == "local" and r.mode == "adaptive":
            assert np.array_equal(yy + 1, lab.label)
        rows.append(dict(file=i, arm=r.arm, mode=r.mode, **g))
    return rows


def md(df):
    def fmt(x):
        if pd.isna(x):
            return "—"
        if isinstance(x, (float, np.floating)):
            return f"{x:.3f}".replace(".", ",")
        return str(x).replace("|", "/")

    return "\n".join(
        [
            "|" + "|".join(df.columns) + "|",
            "|" + "|".join(["---"] * len(df.columns)) + "|",
        ]
        + [
            "|" + "|".join(map(fmt, r)) + "|"
            for r in df.itertuples(index=False, name=None)
        ]
    )


def all_tables():
    summary = frames(N / "summary")
    assert summary.file.nunique() == 56
    primary = summary[(summary.arm == "local") & (summary["mode"] == "adaptive")].copy()
    names = (
        pd.read_csv(HERE.parent / "v12_feature_trials/BASELINE_20.csv")
        .set_index("ID")
        .массив.to_dict()
    )
    primary["массив"] = primary.file.map(
        lambda i: names[i] if i < 200 else SC[(i - 200) // 4]
    )
    primary["nominated"] = primary.apply(
        lambda r: r.nominee != old.name(old.atom(int(r.d))), axis=1
    )
    primary["admitted"] = primary.apply(
        lambda r: r.structural != old.name(old.atom(int(r.d))), axis=1
    )
    screens = frames(N / "screen")
    stab = frames(N / "stability")
    vals = (
        stab.groupby(["file", "h", "model"])
        .agg(
            base_J=("base_J", "mean"),
            reduced_J=("reduced_J", "mean"),
            delta=("delta", "mean"),
            sd=("delta", "std"),
            r=("delta", "size"),
        )
        .reset_index()
    )
    assert vals.r.eq(12).all()
    vals["lower"] = vals.delta - t.ppf(0.975, 11) * vals.sd / np.sqrt(12)
    vals["gain_lower"] = vals.delta - t.ppf(
        1 - 0.025 / vals.groupby("file").h.transform("size"), 11
    ) * vals.sd / np.sqrt(12)
    ss, cc, ww, ll, kk, nm = [], [], [], [], [], []
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(control, FILES))
        persistent = pd.DataFrame(sum(pool.map(diagnose, FILES), []))
        for part in pool.map(analyze, FILES):
            for target, data in zip((ss, cc, ww, ll, kk, nm), part):
                target.extend(data)
        geom = pd.DataFrame(sum(pool.map(brief, FILES), []))
        exch = []
        oracle = []
        for x, y in pool.map(more, FILES):
            exch.extend(x)
            oracle.extend(y)
    repeats = []
    for o in range(4):
        q = frames(OUT / f"outer{o}" / "summary").query(
            "arm=='local' and mode=='adaptive'"
        )
        for row in q.itertuples():
            orig = primary[primary.file == row.file].iloc[0]
            y = read(OUT / f"outer{o}" / "labels" / f"{row.file}.csv")
            b = read(N / "labels" / f"{row.file}.csv")
            assert (
                np.array_equal(y.source_line, b.source_line)
                and len(y) == row.n
                and y.label.nunique() == row.k
            )
            repeats.append(
                dict(
                    file=row.file,
                    outer=o,
                    model="hyper" if o < 2 else "multi",
                    nominee=row.nominee,
                    structural=row.structural,
                    s=row.s,
                    alg=row.alg,
                    k=row.k,
                    reduced=row.reduced,
                    same_nom=row.nominee == orig.nominee,
                    same_structural=row.structural == orig.structural,
                    same_final=row.s == orig.s,
                    same_config=(row.alg, row.k) == (orig.alg, orig.k),
                    ARI=adjusted_rand_score(b.label, y.label),
                )
            )
    reps = pd.DataFrame(repeats)
    assert len(reps) == 224
    syn = summary[(summary.file >= 200) & (summary["mode"] == "adaptive")].copy()
    syn["safe"] = syn.reduced & ~syn.harm.astype(bool)
    test = []
    for arm, g in syn.groupby("arm"):
        x = g.set_index("file")
        b = syn[syn.arm == "B0"].set_index("file")
        wins = (x.safe & ~b.safe).sum()
        loss = (b.safe & ~x.safe).sum()
        test.append(
            dict(
                arm=arm,
                n=len(g),
                reduced=g.reduced.sum(),
                safe=x.safe.sum(),
                harm=x.harm.sum(),
                wins=wins,
                loss=loss,
                p=binomtest(wins, wins + loss, 0.5, alternative="greater").pvalue
                if wins + loss
                else 1.0,
            )
        )
    sensit = pd.DataFrame(ss)
    chars = pd.DataFrame(cc)
    links = pd.DataFrame(kk)
    if len(links):
        links["relative_gain"] = links.relative_NI & (links.Q_gain | links.gain)
    corr = []
    for (i, h), g in screens.groupby(["file", "h"]):
        for col in [
            "trust",
            "continuity",
            "mutual",
            "rank_shift",
            "local_tv",
            "q99",
            "risk",
        ]:
            val = (
                spearmanr(g.J, g[col]).statistic
                if g[col].max() - g[col].min() > 1e-12 and g.J.nunique() > 1
                else np.nan
            )
            corr.append(dict(file=i, h=h, other=col, rho=val))
    # Association with downstream full-file quality, avoiding pseudo-replication of scales.
    actual = pd.concat([links, frames(HERE / "results/control")], ignore_index=True)
    actual = actual[actual["mode"] == "adaptive"].drop_duplicates(["file", "s"])
    screen10 = screens[screens.h == 10].merge(
        actual[["file", "s", "q", "deltaM"]], on=["file", "s"]
    )
    assoc = []
    for i, g in screen10.groupby("file"):
        for col in ["J", "trust", "continuity", "mutual", "q99", "rank_shift", "risk"]:
            for target in ["q", "deltaM"]:
                if (
                    len(g) >= 3
                    and g[col].max() - g[col].min() > 1e-12
                    and g[target].max() - g[target].min() > 1e-12
                ):
                    assoc.append(
                        dict(
                            file=i,
                            criterion=col,
                            target=target,
                            candidates=len(g),
                            rho=spearmanr(g[col], g[target]).statistic,
                        )
                    )
    gate = screens.merge(primary[["file", "d"]], on="file")
    gate = gate[gate.dim < gate.d - 1].copy()
    gate["средний J"] = gate.J >= 0.90 - 1e-12
    gate["Q95"] = gate.q95 <= 0.3 + 1e-12
    gate["Q99"] = gate.q99 <= 0.5 + 1e-12
    gate["локальный TV"] = gate.local_tv <= 0.02 + 1e-12
    gate = (
        gate.groupby(["file", "s"])[["средний J", "Q95", "Q99", "локальный TV"]]
        .all()
        .reset_index()
    )
    gate_rows = []
    for real_file, group in gate.groupby(gate.file < 200):
        cols = list(gate.columns[2:])
        v = group[cols]
        allgood = v.all(axis=1)
        for col in cols:
            extra = v.drop(columns=col).all(axis=1) & ~allgood
            gate_rows.append(
                dict(
                    база="реальные" if real_file else "синтетика",
                    условие=col,
                    составов=len(group),
                    прошли_условие=v[col].sum(),
                    дополнительных_без_условия=extra.sum(),
                )
            )
    comp = summary.merge(
        geom, how="left", on=["file", "arm", "mode"], suffixes=("", "_verified")
    )
    primary = primary.merge(
        geom.query("arm=='local' and mode=='adaptive'")[
            ["file", "median", "q90", "c5", "c15", "c20", "bigq"]
        ],
        on="file",
    )
    assert primary[primary.file < 200].n.sum() == 38733
    return {
        "Составы": pd.DataFrame(nm),
        "Условия допуска": pd.DataFrame(gate_rows),
        "Надёжность рёбер": persistent,
        "Прогноз кластеризации": pd.DataFrame(assoc),
        "Одинаковый бюджет": frames(HERE / "results/control"),
        "Замены позиций": pd.DataFrame(exch),
        "Истинное соседство": pd.DataFrame(oracle),
        "Сводка": primary,
        "Сравнение методов": comp,
        "Парный тест": pd.DataFrame(test),
        "Масштаб и допуски": sensit,
        "Критерии": screens,
        "Связь критериев": pd.DataFrame(corr),
        "Операции": chars,
        "Структура на полном": frames(N / "geometry")
        if list((N / "geometry").glob("*.csv"))
        else pd.DataFrame(),
        "Парная устойчивость": vals,
        "Пострадавшие УИК": pd.DataFrame(ww),
        "Латентные различия": pd.DataFrame(ll),
        "Проверка кандидатов Б": links,
        "Полные повторы": reps,
        "Метки УИК": frames(N / "labels"),
    }


def publish(tabs):
    P = tabs["Сводка"]
    real = P[P.file < 200]
    sy = P[P.file >= 200]
    ss = tabs["Масштаб и допуски"]
    tests = tabs["Парный тест"]
    ops = tabs["Операции"]
    lat = tabs["Латентные различия"]
    rep = tabs["Полные повторы"]
    st = tabs["Парная устойчивость"]
    cl = tabs["Проверка кандидатов Б"]
    arms = tabs["Сравнение методов"]
    cor = tabs["Связь критериев"]
    local = tests[tests.arm == "local"].iloc[0]
    b0 = tests[tests.arm == "B0"].iloc[0]
    deploy = bool(local.p < 0.05 and local.harm <= b0.harm)
    result = (
        "Продолжить отдельную проверку защиты редких сигналов до решения о внедрении."
        if deploy
        else "Сохранить 12.0-D как основную методику. Графовые показатели использовать для диагностики."
    )
    paras = [
        "# Отбор по локальной структуре электоральных профилей. LG1-D",
        f"**{result}** На 20 реальных файлах ({int(real.n.sum()):,} УИК) предварительный фильтр нашёл номинацию в {real.nominated.sum()} случаях, полный структурный допуск получен в {real.admitted.sum()}, окончательно Б приняло сокращение в {real.reduced.sum()}. На 36 свежих синтетических файлах локальный метод дал {local.safe} допустимых сокращений без установленной потери по истине, исходная версия — {b0.safe}. Направленный парный тест преимущества дал p={local.p:.3f}.",
        "Граф и вклад позиции в него вычислимы до выбора алгоритма и k. Пригодность результата для основной типологии потребовала отдельной оценки кластеризации. Отсутствие допуска оставляет открытыми как отсутствие практически достаточного сокращения, так и недостаточную полноту поиска или мощность проверки.",
        "## Реальные файлы",
        md(
            real[
                [
                    "file",
                    "массив",
                    "n",
                    "d",
                    "eligible",
                    "admitted",
                    "dim",
                    "alg",
                    "k",
                    "q",
                    "c10",
                ]
            ]
            .rename(
                columns={
                    "file": "ID",
                    "n": "УИК",
                    "d": "позиций",
                    "eligible": "допустимо на панели",
                    "admitted": "допуск графа",
                    "dim": "итоговая размерность",
                    "q": "Q95",
                    "c10": "C10",
                }
            )
            .sort_values("ID")
        ),
        "Каждая строка УИК получила ровно одну основную метку. УИК имеют одинаковый вес, принадлежность к ТИК исключена из расчётов. Книга содержит исходный и итоговый составы, фиксированные и адаптивные результаты, размерность, Q50/Q90/Q95, доли УИК при четырёх уровнях TV, параметры и геометрию крупнейшей группы. NI при отсутствии кандидата означает тривиальное сравнение с полной базой.",
        "## Сопоставление критериев и масштабов",
        "В таблице показаны медианные ранговые корреляции со средним J для составов одного реального файла на одной шкале. Совпадение сводных рангов не гарантирует сохранения хвоста или конкретной малой группы.",
        md(cor[cor.file < 200].groupby("other", as_index=False).rho.median()),
        md(
            ss[ss.file < 200]
            .groupby("h", as_index=False)
            .agg(
                реальных_файлов=("file", "size"),
                есть_кандидат=("eligible", lambda v: (v > 0).sum()),
                всего_составов=("eligible", "sum"),
            )
        ),
        "Для 100 соседей малой панели недостаточно. Эта шкала добавляется при проверке на полном файле достаточного размера. Условие по всем доступным h задаёт один выбор. Варианты по одному h и альтернативным допускам показаны только для чувствительности.",
        md(
            ss[ss.file < 200]
            .drop_duplicates("file")[["strict", "joint_eligible", "relaxed"]]
            .agg(["sum", lambda v: (v > 0).sum()])
            .rename(index={"sum": "составов", "<lambda>": "файлов"})
            .rename_axis("единица")
            .reset_index()
        ),
        "## Признаки и взаимодействия",
        "Для каждого исходного столбца и каждой локальной пары оценены изменение J и модельной устойчивости при одном составе остальных блоков. Условный эффект совместного исключения или двух слияний — парное изменение средней устойчивости минус сумма отдельных изменений. Положительное значение означает усиление в данной конфигурации. Для диагностических операций использованы три общие пары на модель, поэтому даже положительный эффект является предварительным.",
        md(
            ops[ops.file < 200]
            .groupby("operation", as_index=False)
            .agg(
                медиана_J=("J", "median"),
                медиана_ΔJ=("delta", "median"),
                макс_модуль_взаимодействия=("interaction", lambda s: s.abs().max()),
                только_совместный_выигрыш=("joint_only", "sum"),
            )
        ),
        "Наиболее различающиеся мелкий и крупный масштабы при одиночном исключении приведены ниже. По каждому файлу и масштабу имена и эффекты есть в книге.",
    ]
    exchange = tabs["Замены позиций"]
    xe = exchange[(exchange.file < 200) & (exchange.h == 10)]
    ex = xe.sort_values("exchange_J", ascending=False).drop_duplicates("file").head(3)
    paras += [
        "Условная взаимозаменяемость проверена прямым сравнением двух графов. В первом исключена x, во втором y, все остальные признаки одинаковы. Показаны три наиболее близкие замены из разных файлов при h=10. Совпадение двух изменённых графов само по себе не означает достаточности обоих относительно полного.",
        md(ex[["file", "x", "y", "exchange_J", "omit_x_J", "omit_y_J"]]),
    ]
    single = (
        ops[(ops.file < 200) & (ops.operation == "omit_one") & (ops.model == "multi")]
        .pivot_table(index=["file", "features"], columns="h", values="J")
        .reset_index()
    )
    single["J50−J5"] = single[50] - single[5]
    single = (
        single.sort_values("J50−J5", ascending=False).drop_duplicates("file").head(4)
    )
    paras.append(
        md(
            single[["file", "features", 5, 50, "J50−J5"]].rename(
                columns={5: "J5", 50: "J50"}
            )
        )
    )
    worst = tabs["Пострадавшие УИК"]
    ext = worst[(worst.file < 200) & (worst.model == "multi")]
    paras += [
        "Ниже — примеры наиболее пострадавших строк на панели у лучшего доступного кандидата, включая ближайший к допуску при отказе. J базы оценивается на свежих возмущениях полного профиля. Сильная наблюдаемая потеря при низком J базы сама по себе не отличает редкий сигнал от шумового наблюдения.",
        md(
            ext.sort_values(["loss", "baseline_J"], ascending=[False, False])
            .drop_duplicates("file")
            .head(4)[
                [
                    "file",
                    "uik",
                    "source_line",
                    "h",
                    "loss",
                    "baseline_J",
                    "mean_baseline_J",
                ]
            ]
        ),
        "## Устойчивость окружения и кластеризации",
        md(
            st[st.file < 200]
            .groupby(["model", "h"], as_index=False)
            .agg(
                файлов=("file", "size"),
                среднее_J_базы=("base_J", "mean"),
                среднее_J_проекции=("reduced_J", "mean"),
                подтверждённый_выигрыш=("gain_lower", lambda v: (v > 0.02).sum()),
            )
        ),
        "При отсутствии структурного номинанта обе колонки соответствуют одному профилю. Допуск на целом файле может пропасть из-за хвостовых потерь, нового масштаба или низкой воспроизводимости. Все причины различимы по листам с полной геометрией и парными оценками. Ниже приводятся отдельно относительные результаты проверенных кластерных кандидатов и их абсолютный допуск.",
        md(
            cl[(cl.file < 200) & (cl["mode"] == "adaptive")]
            .groupby("arm", as_index=False)
            .agg(
                файлов=("file", "nunique"),
                форма=("cluster", "sum"),
                относительное_NI=("relative_NI", "sum"),
                выигрыш_при_низком_C10=(
                    "relative_gain",
                    lambda s: (s & ~cl.loc[s.index, "absolute"]).sum(),
                ),
                C10=("absolute", "sum"),
                допущено=("accept", "sum"),
            )
        ),
        "Отдельный кандидат Б оценивался после структурного допуска. В отказных случаях полная база оставалась основной меткой. Строка closest носит диагностический характер и присутствует среди проверок Б только при совпадении с реально проверенным составом.",
        "## Свежая синтетика и сравнения",
        md(
            tests.rename(
                columns={
                    "arm": "подход",
                    "safe": "безопасные",
                    "harm": "с потерей по истине",
                    "wins": "выигрыши относительно Б0",
                    "loss": "проигрыши",
                }
            )
        ),
        "Полный профиль служит нулевой потерей. mean и variance сливают две наименее массовые или изменчивые позиции. Риск выбирает один состав с минимальным модельным риском восстановления. Laplacian Score сливает две наиболее негладкие позиции. На дополнительное подтверждение каждый из этих подходов, как и локальное правило, передаёт максимум один состав. Фактические времена и размеры поискового пространства различаются. Сравнение с А оценивает применение её геометрического состава в Б. Исходный B0 сохраняет собственный исторический бюджет до четырёх номинаций.",
        md(
            sy.groupby("массив", as_index=False).agg(
                генераций=("file", "size"),
                кандидат=("nominated", "sum"),
                допуск_графа=("admitted", "sum"),
                допуск_Б=("reduced", "sum"),
                потери=("harm", "sum"),
            )
        ),
        "Проверка скрытых профилей проводилась после отбора. В таблице — доля сохранённого внутрисемейного TV в среднем по файлам, отдельно для слабого, редкого, перекрёстного и вложенного различий. Для local при отказе панели учитывается полный профиль. Диагностический closest показывает, что было бы передано дальше при принудительной номинации.",
        md(
            lat[lat.axis.eq("внутри семейства")]
            .assign(сценарий=lambda v: v.file.map(lambda i: SC[(i - 200) // 4]))
            .pivot_table(index="сценарий", columns="arm", values="retention")
            .reset_index()
        ),
        "## Воспроизводимость",
        md(
            rep.assign(база=np.where(rep.file < 200, "реальные", "синтетика"))
            .groupby(["база", "model"], as_index=False)
            .agg(
                повторов=("ARI", "size"),
                номинация=("same_nom", "mean"),
                состав_до_Б=("same_structural", "mean"),
                итоговый_состав=("same_final", "mean"),
                алгоритм_и_k=("same_config", "mean"),
                ARI=("ARI", "mean"),
            )
        ),
        "Показатели включают возврат к полному профилю. Высокая повторяемость отказа не подтверждает воспроизводимость сокращённого состава. Два повтора на модель и файл дают лишь описательную оценку. Модели чувствительности не позволяют приписывать отдельным УИК ошибки реального голосования.",
        "## Границы вывода",
        "Доступные наблюдаемые данные позволяют оценить автономный вклад в соседство, условную избыточность и чувствительность к модельному шуму. Разрушение слабых или редких различий возможно при высоком среднем J и даже при улучшении повторяемости. Приближённо взаимозаменяемые признаки можно искать по малой потере при разных составах. Такие результаты остаются зависимыми от метрики, масштаба и доступного банка. Двадцать реальных кампаний являются разработческими, независимая EV1 относится к прежней версии. Четыре генерации на сценарий ограничивают мощность прямого сравнения. Основанием для следующей независимой проверки должны стать заранее фиксированные эффекты на новых территориях.",
        "Формулы, алгоритм, вычислительная сложность и анализ предшественников находятся в METHOD.md. В PROTOCOL.md сохранены условия решения до открытия новых синтетических файлов.",
    ]
    rare = tabs["Истинное соседство"]
    rr = rare[
        rare.area.isin(["редкий подтип", "обычный подтип"])
        & (rare.h == 10)
        & rare.stage.isin(["full", "nominee", "final"])
    ]
    pos = paras.index("## Воспроизводимость")
    paras[pos:pos] = [
        "Соседство известных редких типов при h=10. Доля same_type измеряет, сколько наблюдаемых соседей принадлежит тому же истинному типу. В latent_neighborhood сосед засчитывается, если его латентное TV не превышает истинный радиус h-го соседа, включая равенства. Радиусная метрика допускает несколько эквивалентных ближайших УИК.",
        md(
            rr.groupby(["area", "stage"], as_index=False)[
                ["same_type", "latent_neighborhood"]
            ].mean()
        ),
    ]
    budget = tabs["Одинаковый бюджет"]
    ba = budget[budget["mode"] == "adaptive"].copy()
    ba["база"] = np.where(ba.file < 200, "реальные", "синтетика")
    paras[pos:pos] = [
        "Диагностический контроль равного бюджета. B0_single использует исходный адаптивный ранг «нарушения, размерность, потеря, канонический состав» и одного финалиста. closest принудительно передаёт в Б состав, прошедший больше всего масштабов, даже если локальный фильтр его отклонил. Обе линии получают одинаковый одиночный бюджет подтверждения. Они отделяют консервативность графового фильтра от последующего кластерного отказа.",
        md(
            ba.groupby(["база", "arm"], as_index=False).agg(
                кандидатов=("s", "size"),
                форма=("cluster", "sum"),
                абсолютное_C10=("absolute", "sum"),
                допуск=("accept", "sum"),
            )
        ),
    ]
    g = tabs["Структура на полном"]
    realshape = (
        g[g.file < 200]
        .groupby("file", as_index=False)
        .agg(
            наименьший_J=("J", "min"),
            наибольшая_Q99=("q99", "max"),
            максимальная_потеря_TV=("local_tv", "max"),
        )
    )
    paras[4:4] = [
        "Два думских массива дали кандидатов на панели. На полном массиве в Алтайском крае обнаружены хвостовые потери при h=5 и потеря локального TV выше 0,02. В Волгоградской области локальная потеря TV превысила 0,02 уже при h=10. Средний J в обоих случаях остался высоким.",
        md(realshape),
    ]
    paras += [
        "На свежих данных обнаружены оба вида ограничений. Все четыре точных дубликата распознаны до кластеризации. Исходный кластерный допуск затем отклонил их из-за недостаточного C10 и неопределённости парной устойчивости. Напротив, в четырёх генерациях двух неравных типов Б0 допустило сокращение без заметной потери скрытого TV или истинного ARI, а локальный фильтр сохранил полную размерность. Жёсткое сохранение порядка ближайших УИК внутри типа тем самым отвергает сокращение, полезное для устойчивого разделения самих типов."
    ]
    predictive = tabs["Прогноз кластеризации"]
    if len(predictive):
        rp = (
            predictive[predictive.file < 200]
            .groupby(["criterion", "target"])
            .rho.median()
            .unstack()
            .reset_index()
        )
        paras += [
            "## Связь с последующей кластеризацией",
            "Медианы внутримассивных ранговых корреляций на реальных файлах при h=10. q — полный Q95 адаптивной кластеризации кандидата, deltaM — изменение ARI при мультиномиальном возмущении. В расчёт вошли файлы минимум с тремя различными проверенными составами и изменчивыми показателями. Составы поступили из короткого списка финалистов, поэтому оценки имеют описательный характер.",
            md(rp),
        ]
    spectra = ops[(ops.file < 200) & (ops.h == 10) & (ops.model == "multi")][
        ["file", "s", "J", "lambda2"]
    ]
    paras += [
        "Вклад спектрального критерия оценён на тех же графах. Для подтверждения локальности полезно сопоставлять связь всего графа с потерей окружения конкретного УИК. При λ₂<10⁻⁸ граф практически несвязен. Среди "
        + str(len(spectra))
        + " проверенных операций на реальных панелях таких случаев "
        + str(int((spectra.lambda2 < 1e-8).sum()))
        + ". Один спектральный показатель не обеспечивает требуемого контроля малых областей."
    ]
    wall = sum(P.seconds) / 60
    paras += [
        f"Сумма длительностей исходных заданий для 56 файлов составила {wall:.1f} минут при суммировании времени отдельных файлов; сюда входят все контрольные номинации и повторно используемые результаты. Внешние повторы и диагностический контроль бюджета требуют дополнительного времени."
    ]
    pers = tabs["Надёжность рёбер"]
    pr = (
        pers[(pers.file < 200) & (pers.arm == "closest")]
        .groupby(["h", "edges"], as_index=False)
        .agg(
            доля_рёбер=("share", "mean"),
            доля_УИК_с_рёбрами=("coverage", "mean"),
            сохранено=("recall", "mean"),
            потеря_Q95=("loss_q95", "mean"),
        )
    )
    paras += [
        "## Воспроизводимые рёбра",
        "Дополнительная диагностика отделяет рёбра полного графа, появившиеся минимум в трёх из четырёх новых реализаций каждой модели. На панели для ближайшего к допуску состава сравнивается полнота сохранения этих и остальных рёбер. Сначала усредняем по УИК, у которых есть ребро соответствующего класса, затем по файлам. УИК без таких рёбер входят в оценку покрытия. Эти четыре повтора служат диагностикой условной воспроизводимости. Критерий не использован для номинации.",
        md(pr),
        "Оценка защищённых рёбер при низком покрытии не позволяет сделать вывод обо всех УИК. Для дальнейшего исследования можно заранее зафиксировать правило оценки воспроизводимого соседства с отдельной защитой строк без надёжных рёбер и проверить его на новых генерациях.",
    ]
    gates = tabs["Условия допуска"]
    paras += [
        "## Какие ограничения действовали",
        "Диагностическое снятие каждого панельного условия по отдельности при сохранении остальных. Единица подсчёта — состав в конкретном файле. Это анализ чувствительности исходных измерений.",
        md(gates),
    ]
    (HERE / "REPORT.md").write_text("\n\n".join(paras) + "\n")
    with pd.ExcelWriter(
        HERE / "Local_graph.xlsx",
        engine="xlsxwriter",
        engine_kwargs={
            "options": {"strings_to_formulas": False, "strings_to_urls": False}
        },
    ) as xl:
        for name, df in {
            "Сводка": tabs["Сводка"],
            "Сравнение методов": tabs["Сравнение методов"],
            **tabs,
        }.items():
            df.to_excel(xl, sheet_name=name, index=False)
            ws = xl.sheets[name]
            ws.freeze_panes(1, 2)
            ws.autofilter(0, 0, len(df), len(df.columns) - 1)
            for j, k in enumerate(df.columns):
                ws.set_column(
                    j,
                    j,
                    min(
                        45,
                        max(
                            len(str(k)) + 2,
                            max([len(str(x)) + 1 for x in df[k].head(12)] + [9]),
                        ),
                    ),
                )
    wb = load_workbook(HERE / "Local_graph.xlsx", read_only=True)
    for name, df in tabs.items():
        assert not len(df) or wb[name].max_row == len(df) + 1
    wb.close()
    tdir = HERE / "tables"
    tdir.mkdir(exist_ok=True)
    for name, df in tabs.items():
        df.to_csv(tdir / (name + ".csv"), index=False)


if __name__ == "__main__":
    publish(all_tables())
