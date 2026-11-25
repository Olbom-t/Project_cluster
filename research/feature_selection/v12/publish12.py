from study import *
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from matplotlib.backends.backend_pdf import PdfPages

REGIONS = (
    "Алтайский край",
    "Краснодарский край",
    "Москва",
    "Московская область",
    "Орловская область",
    "Ростовская область",
)
SCENARIOS = (
    "Две хорошо разделённые группы",
    "Три хорошо разделённые группы",
    "Четыре группы неравных размеров",
    "Пять типов, два соседних",
    "Шесть хорошо разделённых групп",
    "Слабый контраст внутри двух ветвей",
    "Двухуровневая структура",
    "Непрерывный градиент",
)


def title(code):
    i = int(code) - 1
    return REGIONS[i // 2] + " · " + ("Дума" if i % 2 == 0 else "президент")


def read(section):
    files = sorted((OUT / section).glob("*.csv"))
    return pd.concat(
        [pd.read_csv(p, dtype={"s": str}).assign(case=p.stem) for p in files],
        ignore_index=True,
    )


def tab(names, rows):
    return "\n".join(
        ["|" + "|".join(names) + "|", "|" + "|".join("---" for _ in names) + "|"]
        + ["|" + "|".join(map(str, r)) + "|" for r in rows]
    )


def fmt(x, n=2):
    return "—" if pd.isna(x) else f"{x:.{n}f}".replace(".", ",")


def pc(x):
    return fmt(100 * x, 1)


def writer(name, *sections):
    (HERE / name).write_text("\n\n".join(sections) + "\n")


def algo(r):
    return ("М" if r.alg == "medoids" else "И") + str(int(r.k))


def parts(d):
    a = d.case.str.split("_", expand=True)
    d = d.copy()
    d["file"] = a[0]
    d["noise"] = a[1]
    d["replicate"] = a[2].astype(int)
    return d


def plots(grid, fixed, base):
    with PdfPages(HERE / "CURVES.pdf") as pdf:
        for election in (1, 0):
            fig, axes = plt.subplots(
                6, 3, figsize=(12, 15), sharex=True, layout="constrained"
            )
            fig.suptitle("Дума" if election else "Президентские выборы", fontsize=17)
            for ax, col in zip(
                axes[0],
                [
                    "Внутригрупповой Q95, п. п.",
                    "Охват при 10 п. п., %",
                    "ARI фиксированного разбиения",
                ],
            ):
                ax.set_title(col, fontsize=11)
            for j in range(6):
                code = f"{2 * j + 2 - election:02}"
                r = base.loc[code]
                for alg, color, label in [
                    ("hierarchy", "#426b98", "Иерархия"),
                    ("medoids", "#a34424", "Медоиды"),
                ]:
                    g = grid[(grid.case == code) & (grid.alg == alg)].sort_values("k")
                    axes[j, 0].plot(
                        g.k, 100 * g.q, "o-", color=color, ms=2, label=label
                    )
                    axes[j, 1].plot(g.k, 100 * g.c10, "o-", color=color, ms=2)
                    axes[j, 1].plot(g.k, 100 * g.obs10, ":", color=color)
                    for model, style in [("hyper", "-"), ("multi", "--")]:
                        s = fixed[
                            (fixed.case == code)
                            & (fixed.alg == alg)
                            & (fixed.model == model)
                        ].sort_values("k")
                        axes[j, 2].plot(s.k, s.ari, style, color=color)
                axes[j, 0].set_ylabel(REGIONS[j], fontsize=8)
                for ax in axes[j]:
                    ax.axvline(r.k, color=".45", alpha=0.5, lw=0.8)
                    ax.grid(alpha=0.15)
                    ax.set_xscale("log", base=2)
                    ax.set_xticks([2, 5, 12, 32, 80], ["2", "5", "12", "32", "80"])
            for ax in axes[-1]:
                ax.set_xlabel("Число групп k")
            axes[0, 0].legend(fontsize=8)
            fig.supxlabel(
                "Охват: сплошная — блочная оценка, точки — наблюдаемая. ARI: сплошная — H, штриховая — M. Вертикаль — выбранное k.",
                fontsize=8,
            )
            pdf.savefig(fig)
            plt.close(fig)


def main():
    dec = read("decisions")
    base = dec[dec["mode"] == "default"].set_index("case").sort_index()
    grid = read("grid")
    fixed = read("fixed_grid")
    groups = read("groups")
    fresh = read("fresh")
    dev = read("dev")
    native = read("native")
    intense = read("intensity")
    pair_errors = pd.read_csv(OUT / "controls/split_merge.csv")
    domain = pd.read_csv(OUT / "controls/rule_domain.csv", dtype={"case": str})
    diag = pd.read_csv(HERE / "diagnosis.csv", dtype={"key": str})
    abl = pd.read_csv(OUT / "controls/ablations.csv", dtype={"file": str})
    control = pd.read_csv(OUT / "controls/rostov.csv", dtype={"s": str})
    outer = parts(read("outer"))
    og = parts(read("outer_groups"))
    bc = read("B_choices")
    candidates_all = read("B_candidates")
    original = bc[~bc.case.str.contains("_")]
    candidates = candidates_all[~candidates_all.case.str.contains("_")]
    replays = parts(bc[bc.case.str.contains("_")])
    casenames = original.set_index(["case", "mode"]).s
    replays["same_set"] = [
        r.s == casenames.loc[(r.file, r.mode)] for r in replays.itertuples()
    ]
    native_rows = []
    labels = []
    summary = []
    for code, r in base.iterrows():
        n = int(r.n)
        gg = grid[grid.case == code]
        c9 = (
            pd.read_csv(HERE.parent / f"v9/results/{code}/previous.csv")
            .query("method=='9_full'")
            .iloc[0]
        )
        g9 = gg[(gg.alg == c9.alg) & (gg.k == c9.k)].iloc[0].copy()
        g9["q"] = c9.q95
        z10 = pd.read_csv(HERE.parent / f"v10/results/real/{code}/summary.csv")
        g10 = z10[z10["mode"] == "full"].iloc[0]
        z11 = pd.read_csv(HERE.parent / f"v11/results/historical/{code}.csv")
        g11 = z11[z11.kind == "base"].iloc[0]
        b11 = z11[z11.kind == "B"].iloc[0]
        for ver, g in [("9", g9), ("10", g10), ("11", g11), ("12", r)]:
            native_rows.append(
                dict(file=code, version=ver, alg=g.alg, k=g.k, q=g.q, c10=g.c10)
            )
        y = pd.read_csv(OUT / "labels" / f"{code}.csv")
        y["file"] = code
        for mode in ("fixed", "adaptive"):
            by = pd.read_csv(OUT / "B_labels" / f"{code}_{mode}.csv")
            assert by.source_line.equals(y.source_line)
            y["B_" + mode] = by.label
        row = dict(
            file=code,
            region=title(code),
            n=n,
            base_alg=r.alg,
            base_k=r.k,
            base_q=r.q,
            q11_B=b11.q,
            c10=r.c10,
            obs10=r.obs10,
        )
        for m in old.v.MODELS:
            files = sorted((OUT / "peers").glob(f"{code}_{m}_*.npz"))
            for kind in ("joint", "fixed"):
                arr = np.stack([np.load(p)[kind] for p in files]).mean(0)
                y[f"{kind}_{m}_adjusted_J"] = arr
                row[f"weak_{kind}_{m}"] = (arr < 0.5).mean()
        choice = original[
            (original.case == code) & (original["mode"] == "adaptive")
        ].iloc[0]
        row.update(
            B_alg=choice.alg,
            B_k=choice.k,
            B_dim=choice.dim,
            B_s=choice.s,
            B_q=choice.q,
            B_c10=choice.c10,
            base_median=r["median"],
            base_q90=r.q90,
            base_c5=r.c5,
            base_c15=r.c15,
            base_c20=r.c20,
            big_n=r.big,
            big_q95=r.bigq,
            worst_q95=r.worst,
        )
        labels.append(y)
        summary.append(row)
    labels = pd.concat(labels, ignore_index=True)
    summary = pd.DataFrame(summary)
    prev = pd.DataFrame(native_rows)
    plots(grid, fixed, base)
    agg = (
        outer.groupby(["file", "model", "mode"])
        .agg(
            R=("ari", "size"),
            ARI=("ari", "mean"),
            SE=("ari", lambda x: x.std() / np.sqrt(len(x))),
            same_k=("same_k", "mean"),
            same_alg=("same_alg", "mean"),
            peer=("peer", "mean"),
        )
        .reset_index()
    )
    summary["C10_target"] = summary.c10 >= 0.90
    summary["dip_p"] = [base.loc[code, "dip_p"] for code in summary.file]
    for model in old.v.MODELS:
        jj = agg[(agg["mode"] == "joint") & (agg.model == model)].set_index("file")
        summary["joint_ARI_" + model] = summary.file.map(jj.ARI)
    summary["interpretation"] = [
        ("Рабочая разметка. " + " ".join(flags))
        if flags
        else "Достигнуты критерии качества, повторяемости и мультимодальности проекций."
        for r in summary.itertuples()
        for flags in [
            [
                msg
                for yes, msg in [
                    (not r.C10_target, "Охват C10 ниже 90%."),
                    (r.joint_ARI_hyper < 0.5, "Средний H при перевыборе ниже 0,50."),
                    (r.joint_ARI_multi <= 0, "Средний M при перевыборе неположителен."),
                    (
                        r.dip_p >= 0.05,
                        "Проекционный тест не обнаружил мультимодальности.",
                    ),
                ]
                if yes
            ]
        ]
    ]
    full_support = []
    for code, gg in grid.groupby("case"):
        score = fixed[fixed.case == code].pivot(
            index=["alg", "k"], columns="model", values="ari"
        )
        candidates_full = gg.to_dict("records")
        for r in candidates_full:
            r["H"] = score.loc[key(r), "hyper"]
            r["M"] = score.loc[key(r), "multi"]
        win, reason = setting(candidates_full)
        orig = base.loc[code]
        full_support.append(
            dict(
                file=code,
                tuned_alg=orig.alg,
                tuned_k=orig.k,
                full_alg=win["alg"],
                full_k=win["k"],
                match=(orig.alg, orig.k) == key(win),
                full_q=win["q"],
                full_c10=win["c10"],
                reason=reason,
            )
        )
    full_support = pd.DataFrame(full_support)
    coverage_limits = []
    for (code, alg), gg in grid.groupby(["case", "alg"]):
        supports = gg[(gg.H >= 0.5) & (gg.M > 0) & (gg.sil > 0)]
        coverage_limits.append(
            dict(
                file=code,
                alg=alg,
                max_C10=gg.c10.max(),
                max_observed10=gg.obs10.max(),
                max_C10_supported=supports.c10.max(),
                max_C15=gg.c15.max(),
                max_C20=gg.c20.max(),
                min_Q=gg.q.min(),
                raw_target=gg.obs10.max() >= 0.90,
                verified_target=gg.c10.max() >= 0.90,
            )
        )
    coverage_limits = pd.DataFrame(coverage_limits)
    grepeat = (
        og.groupby(["file", "noise", "mode", "group"])
        .J.agg(["mean", "std", "size"])
        .reset_index()
    )
    names = {
        "default": "Основное",
        "minimal": "Минимально достаточное",
        "marginal": "Предельный выигрыш",
        "pareto": "Минимакс на Парето-фронте",
        "0.8": "Охват 80%",
        "0.95": "Охват 95%",
        "9rank": "Правило 9, общий расчёт",
        "10rank": "Правило 10, общий расчёт",
        "11rank": "Правило 11, общий расчёт",
    }
    comp = []
    for m, g in dec.groupby("mode"):
        comp.append(
            [
                names[m],
                fmt(g.k.mean(), 1),
                pc(g.q.mean()),
                pc(g.c10.mean()),
                int((g.c10 >= 0.90).sum()),
                fmt(g.H.mean()),
                fmt(g.M.mean()),
            ]
        )
    sens = []
    for code in base.index:
        by = dec[dec.case == code].set_index("mode")
        sens.append(
            [
                title(code),
                *[
                    algo(by.loc[m])
                    for m in ("0.8", "default", "0.95", "minimal", "marginal", "pareto")
                ],
            ]
        )
    a = diag[diag.k > 3]
    veto = a[["veto_H", "veto_M", "veto_sil"]].any(axis=1)
    at = []
    for (allowed, rule), gr in abl.groupby(["allowed", "rule"]):
        if allowed == "both" or rule in ("11_veto_H_M_sil", "10_same_domain"):
            at.append(
                [
                    allowed,
                    rule,
                    fmt(gr.k.mean(), 1),
                    int(gr.k.eq(3).sum()),
                    pc(gr.q.mean()),
                    pc(gr.c10.mean()),
                ]
            )
    writer(
        "DIAGNOSIS.md",
        "# Почему 11.0.1-D укрупняла группы",
        f"На неизменных настроечных панелях воспроизведены решения всех 12 файлов. Из {len(a)} вариантов k>3 один или несколько запретов с допуском 0,02 сработали в {veto.sum()}. По H отсечено {a.veto_H.sum()}, по M — {a.veto_M.sum()}, по силуэту — {a.veto_sil.sum()}. Счётчики пересекаются. Из {a.quality_gate.sum()} вариантов, где выигрыш Q95 прошёл практический и блочный критерии, {int((a.quality_gate & veto).sum())} были исключены этим запретом. Высокая воспроизводимость большой группы повышает общий ARI, однако прежний алгоритм отдельно не требовал её однородности при выборе масштаба.",
        "В контролируемой замене меняется только правило ранжирования или набор разрешённых запретов. Во всех строках одной экспериментальной ячейки совпадают полные признаки, расстояния, подгонки, обучающие потоки и сетка 3–80. У версии 9 на общей широкой сетке показана только ранговая часть без её прежней калибровки максимума. Отдельное сравнение с исходной калибровкой приведено в основной книге. Q95 и охват проверены на всех УИК.",
        tab(
            [
                "Методы",
                "Правило и активные запреты",
                "Среднее k",
                "Файлов с k=3",
                "Q95, п. п.",
                "C10, %",
            ],
            at,
        ),
        f"Для победителей 11 средний панельный Жаккар крупнейшей группы в H составил {fmt(diag[diag.selected].largeJ_H.mean(), 3)}, малых групп — {fmt(diag[diag.selected].smallJ_H.mean(), 3)}. На алтайском думском файле исходная иерархическая настройка с k=3 объединила 1 825 из 1 834 УИК в группу с Q95 38,8 п. п. В прежнем выборе масштаба не было условия, которое могло бы отклонить такое сочетание крупного размера и неоднородности.",
        "## Сетка, правило и объём наблюдений",
        tab(
            [
                "Когорта",
                "Геометрия для выбора",
                "Правило и сетка",
                "Среднее k",
                "Полный Q95, п. п.",
                "Полный C10, %",
                "Истинный ARI",
            ],
            [
                [
                    co,
                    scope,
                    tag,
                    fmt(g.k.mean(), 2),
                    pc(g.full_q.mean()),
                    pc(g.full_c10.mean()),
                    fmt(g.true_ari.mean(), 3),
                ]
                for (co, scope, tag), g in domain.groupby(
                    ["cohort", "domain", "method"]
                )
            ],
        ),
        "Сначала меняется правило при прежних точках 3, 5, 8, 12, 20, 32, 50 и 80; затем добавляются 2, 4 и 6. Панельная и полная исторические строки используют одинаковые настроечные H/M, но разные данные для измерения качества и разделимости. Показанный итог всегда измерен на всех строках. На новой синтетике n=192, панель совпадает с полным файлом. Улучшение на двух- и шестигрупповых сценариях частично связано с прямой доступностью нужного k.",
        "Силуэт по отдельности почти воспроизводит укрупнение. Разрешение только одного кластеризатора снижает свободу выбора, но сохранение всех запретов по-прежнему ведёт к малым k. При отказе от запретов и сохранении проверок предельного улучшения среднее k резко растёт. Следовательно, одного расширения сетки было недостаточно. Сам размер крупнейшей группы не вводился как запрет.",
    )
    srows = []
    nt = []
    for sc in range(1, 9):
        g = fresh[(fresh.sc == sc) & (fresh["mode"] == "default")]
        gt = int(g.true_k.iloc[0])
        srows.append(
            [
                SCENARIOS[sc - 1],
                gt or "—",
                " / ".join(str(int(x)) for x in g.sort_values("rep").k),
                int((g.k == gt).sum()) if gt else "—",
                fmt(g.ari.mean(), 3),
                int((g.dip_p < 0.05).sum()),
                pc(g.c10.mean()),
            ]
        )
        n = native[native.case.str.startswith(str(sc) + "_")]
        nt.append(
            [
                SCENARIOS[sc - 1],
                *[
                    fmt(n[n.version == v].ari.mean(), 3)
                    + " / "
                    + fmt(n[n.version == v].k.mean(), 1)
                    for v in ("v9", "v10", "v11")
                ],
                fmt(g.ari.mean(), 3) + " / " + fmt(g.k.mean(), 1),
            ]
        )
    ns = (
        intense.assign(sc=intense.case.str.split("_").str[0].astype(int))
        .groupby(["fraction", "model"])
        .agg({"ari_joint": "mean", "ari_fixed": "mean", "truth": "mean"})
        .reset_index()
    )
    writer(
        "SYNTHETIC.md",
        "# Независимая проверка структуры",
        "24 прежние генерации использованы как разработческие. Новая серия включает 72 файла по 192 строки, восемь сценариев и по три генерации для числа голосов 130, 900 и 2600. Истинные метки используются только при оценивании. В случае вложенной структуры плоская разметка оценивается по нижним четырём группам. Проекционный dip-тест характеризует мультимодальность без указания числа классов.",
        tab(
            [
                "Сценарий",
                "Истинное k",
                "Выбранное k в девяти файлах",
                "Точно /9",
                "ARI к истине",
                "dip p<0,05 /9",
                "C10, %",
            ],
            srows,
        ),
        "Для слабого контраста восстановление верхнего разделения может давать высокий силуэт при потере внутренних различий. На градиенте метки остаются рабочими группами, показателя ARI к единственной истине нет.",
        "## Дробление и объединение истинных групп",
        tab(
            [
                "Сценарий",
                "Пар собственного типа разделено, %",
                "Пар разных типов объединено, %",
                "ARI к верхнему уровню",
                "ARI к нижнему уровню",
            ],
            [
                [
                    SCENARIOS[sc - 1],
                    pc(g.split.mean()),
                    pc(g.merged.mean()),
                    fmt(g.coarse_ARI.mean(), 3),
                    fmt(g.fine_ARI.mean(), 3),
                ]
                for sc, g in pair_errors[pair_errors["mode"] == "default"].groupby("sc")
            ],
        ),
        "Знаменатель различен для двух ошибок. Каждая доля усреднена по девяти файлам. Известные уровни вложенной структуры оцениваются после выбора разметки.",
        "## Архивные правила на тех же новых файлах",
        tab(
            ["Сценарий", "9 · ARI / k", "10 · ARI / k", "11 · ARI / k", "12 · ARI / k"],
            nt,
        ),
        "Здесь использованы собственные исходные панели, калибровочные повторы и правила каждого архива для полного профиля. Для контролируемой замены с одинаковой оценкой качества см. столбцы 9rank, 10rank и 11rank в книге.",
        "## Стресс-тест интенсивности",
        tab(
            [
                "Доля голосов",
                "Модель",
                "ARI при полном выборе",
                "ARI при фиксированных параметрах",
                "ARI к истине при перевыборе",
            ],
            [
                [
                    fmt(r.fraction),
                    r.model,
                    fmt(r.ari_joint, 3),
                    fmt(r.ari_fixed, 3),
                    fmt(r.truth, 3),
                ]
                for r in ns.itertuples()
            ],
        ),
        "Для каждого из 72 файлов заново запущено по три полных опыта при каждой интенсивности и модели. Средние условны по этим сценариям. Для вывода о дискретности непрерывный случай рассматривается отдельно.",
    )
    hist = []
    sts = []
    for code, r in base.iterrows():
        g = prev[prev.file == code].set_index("version")
        hist.append(
            [
                title(code),
                int(r.n),
                *[algo(g.loc[v]) for v in ("9", "10", "11", "12")],
                pc(g.loc["11", "q"]) + " → " + pc(r.q),
                " / ".join(pc(r["c" + str(t)]) for t in LEVELS),
                pc(r.obs10),
                str(int(r.big)) + " / " + pc(r.bigq),
                pc(r.worst),
            ]
        )
        for m in old.v.MODELS:
            a0 = agg[(agg.file == code) & (agg.model == m)].set_index("mode")
            rr = a0.loc["joint"]
            sts.append(
                [
                    title(code),
                    m,
                    int(rr.R),
                    *[
                        fmt(a0.loc[v, "ARI"])
                        for v in ("fixed", "k_only", "algorithm_only", "joint")
                    ],
                    fmt(rr.SE, 3),
                    pc(rr.same_k),
                    pc(rr.same_alg),
                    pc(summary.set_index("file").loc[code, "weak_joint_" + m]),
                ]
            )
    writer(
        "HISTORICAL.md",
        "# Полные профили и повторный выбор на 12 исторических массивах",
        "Все 29 743 УИК получили исходную метку полного профиля и одну основную метку Б в адаптивном режиме. И означает среднее связывание с переназначением к медоидам, М — K-Medoids. Для 9 использованы архивные базовые параметры и Q95 из строк 9_full в previous.csv, C10 пересчитан на общей сетке, для 10 — строка full/baseline, для 11 — base. В таблице показаны параметры и Q95 полных профилей. Прежняя основная Б для ростовской Думы имела Q95 25,17 п. п., полная база — 25,21 п. п.",
        tab(
            [
                "Массив",
                "УИК",
                "9",
                "10",
                "11",
                "12",
                "Q95 11 → 12, п. п.",
                "C5 / C10 / C15 / C20, %",
                "O10, %",
                "Крупнейшая, УИК / Q95",
                "Худшая Q95",
            ],
            hist,
        ),
        "## Достижимость на думских массивах",
        tab(
            [
                "Массив",
                "Метод",
                "Лучший O10, %",
                "Лучший C10, %",
                "Лучший C15, %",
                "Лучший C20, %",
            ],
            [
                [
                    title(r.file),
                    r.alg,
                    pc(r.max_observed10),
                    pc(r.max_C10),
                    pc(r.max_C15),
                    pc(r.max_C20),
                ]
                for r in coverage_limits.itertuples()
                if int(r.file) % 2 == 1
            ],
        ),
        "Максимумы вычислены раздельно по каждому столбцу. Они могут приходиться на разные k. Исчерпаны 22 исследованные конфигурации. Математическая недостижимость среди любых разбиений не доказана, и данных недостаточно, чтобы отнести всю нехватку охвата к конкретному кластеризатору.",
        "## Изменение приоритетов и чувствительность к охвату",
        tab(
            [
                "Правило",
                "Среднее k",
                "Q95, п. п.",
                "C10, %",
                "Файлов C10≥90%",
                "Панель H",
                "Панель M",
            ],
            comp,
        ),
        tab(
            ["Массив", "τ=0,80", "τ=0,90", "τ=0,95", "minimal", "marginal", "pareto"],
            sens,
        ),
        f"В дополнительной диагностике заменили настроечные H/M полными оценками по 12 независимым повторам каждой конфигурации, сохранив геометрию, допуски и правило выбора. Пара метод–k совпала в {int(full_support.match.sum())}/12 файлах. Это измеряет чувствительность к точности и масштабу оценки поддержки. Для основной классификации настройки остаются предзарегистрированными.",
        "На исторических файлах базовый и минимально достаточный режимы дали одинаковые основные настройки. Специальная защита разделённого масштаба нужна прежде всего для хорошо разделимых генераций. Предельное правило часто останавливалось у k=2–3 и давало нулевой средний C10. Минимакс на Парето-фронте снижал размерность разбиения ценой охвата. Поэтому для рабочей цели выбран порядок с явным требованием к охвату. По измеренным внешним повторам это решение следует характеризовать отдельно по устойчивости.",
        "## Что меняется при повторе полного файла",
        tab(
            [
                "Массив",
                "Модель",
                "R",
                "ARI фикс.",
                "ARI выбор k",
                "ARI выбор метода",
                "ARI оба",
                "SE обоих",
                "То же k, %",
                "Тот же метод, %",
                "Слабые УИК, %",
            ],
            sts,
        ),
        "Слабые УИК определены после усреднения индивидуального Жаккара с поправкой на случайность по всем повторам. Частота совпадения k отражает только число групп. В Excel раздельно сохранены групповые показатели фиксированного и повторно выбранного разбиений, наблюдаемая и блочная однородность конфигураций и индивидуальные показатели.",
        "[Кривые на всех 12 массивах](CURVES.pdf)",
    )
    br = []
    brs = []
    for code in base.index:
        for mode in ("fixed", "adaptive"):
            r = original[(original.case == code) & (original["mode"] == mode)].iloc[0]
            cc = candidates[(candidates.case == code) & (candidates["mode"] == mode)]
            br.append(
                [
                    title(code),
                    mode,
                    int(r.search_pool),
                    len(cc),
                    int(cc.cluster.sum()),
                    int(cc.absolute.sum()),
                    int(cc.status.eq("NI").sum()),
                    int(cc["accept"].sum()),
                    int(r.dim),
                    algo(r),
                    pc(r.q),
                    pc(r.c10),
                ]
            )
            for model in old.v.MODELS:
                h = replays[
                    (replays.file == code)
                    & (replays["mode"] == mode)
                    & (replays.noise == model)
                ]
                brs.append(
                    [
                        title(code),
                        mode,
                        model,
                        len(h),
                        int(h.reduced.sum()),
                        int(h.same_set.sum()),
                        fmt(h.ari_procedure.mean()),
                    ]
                )
    bs = read("B_synthetic")
    bs["sc"] = bs.case.str.extract(r"S(\d+)_")[0].astype(int)
    dictionary = []
    for code in base.index:
        vv = pd.read_csv(HERE.parent / f"v11/results/historical/{code}.features")
        sets = set(candidates[candidates.case == code].s) | set(
            original[original.case == code].s
        )
        if code == "11":
            sets.update(control.s)
        for st in sorted(sets):
            blocks = old.spec(st)
            for v in vv.itertuples():
                block = next((b for b in blocks if b >> (v.j - 1) & 1), 0)
                dictionary.append(
                    dict(
                        file=code,
                        s=st,
                        j=v.j,
                        feature=v.feature,
                        block=block,
                        operation="пропуск"
                        if not block
                        else "отдельно"
                        if block.bit_count() == 1
                        else "сумма",
                    )
                )
    dictionary = pd.DataFrame(dictionary)
    from scipy.stats import binomtest

    rostov_rate = []
    for model in old.v.MODELS:
        hv = replays[
            (replays.file == "11")
            & (replays["mode"] == "adaptive")
            & (replays.noise == model)
        ]
        hits = int(hv.reduced.sum())
        if len(hv):
            interval = binomtest(hits, len(hv)).proportion_ci(0.95, method="exact")
            rostov_rate.append(
                f"{model} {hits}/{len(hv)} (95%-й интервал {pc(interval.low)}–{pc(interval.high)}%)"
            )
    rostov_text = "; ".join(rostov_rate)
    ro = control[control.s == "1040.3014.12329"].iloc[0]
    other = control[control.s != ro.s]
    writer(
        "FEATURES.md",
        "# Повторная оценка направления Б",
        "Номинанты проверены на полной матрице УИК. В таблице отдельно показано число прошедших относительную форму, абсолютный C10 и модельный тест NI. Один кандидат может пройти несколько условий. Для назначения нужны все условия и применимый критерий выигрыша. Каждый результат относится к фактически исследованному банку.",
        tab(
            [
                "Массив",
                "Режим",
                "В банке",
                "Номинанты",
                "Форма",
                "C10≥90%",
                "NI",
                "Все условия",
                "Итоговая размерность",
                "Итог",
                "Q95",
                "C10, %",
            ],
            br,
        ),
        f"При адаптивном отборе проверен {len(candidates[candidates['mode'] == 'adaptive'])} состав с учётом повторения по разным файлам. Относительную форму прошли {int(candidates[candidates['mode'] == 'adaptive'].cluster.sum())}, абсолютный C10 — {int(candidates[candidates['mode'] == 'adaptive'].absolute.sum())}, одновременно оба условия — {int((candidates[candidates['mode'] == 'adaptive'].cluster & candidates[candidates['mode'] == 'adaptive'].absolute).sum())}. Поэтому увеличение числа модельных повторов само по себе не могло изменить конечное назначение на исходных файлах.",
        "## Дополнительный синтетический контроль Б",
        tab(
            [
                "Режим",
                "Сценарий 11",
                "Файлов",
                "Сокращений",
                "Точных совпадений известных блоков",
                "Ошибочных сокращений",
                "Средний ARI к типам",
            ],
            [
                [
                    m,
                    sc,
                    len(g),
                    int(g.reduced.sum()),
                    int(g.exact.sum()) if g.exact.notna().any() else "—",
                    int(g.false_reduction.sum())
                    if g.false_reduction.notna().any()
                    else "—",
                    fmt(g.latent.mean(), 3),
                ]
                for (m, sc), g in bs.groupby(["mode", "sc"])
            ],
        ),
        "В обоих режимах по четыре сокращения на 24 файлах. В каждом режиме один выбор потерял известную информативную структуру. Абсолютный фильтр ограничивает принятие сокращений на неоднородной базе, но не гарантирует сохранения слабого сигнала. Номера 1–3 обозначают точную или приближённую избыточность, 4–5 — слабый или совместный сигнал, 6 — нестабильный блок, 7 — градиент, 8 — пять типов. У каждого генератора по три новых файла. Полный профиль может остаться основным даже при точно известной геометрической избыточности, если отсутствует достижение абсолютного прикладного уровня или модельная поддержка.",
        "## Полный повтор отбора",
        tab(
            [
                "Массив",
                "Режим",
                "Модель",
                "Повторов",
                "Любое сокращение",
                "Исходный состав",
                "Средний ARI полного отбора",
            ],
            brs,
        ),
        "## Проверка взаимозаменяемости в Ростовской области",
        f"При полном повторении адаптивного отбора частота любого принятого сокращения составила {rostov_text}. Биномиальные интервалы условны по этому файлу и модели. По 11 другим файлам два повтора на модель дают только предварительную оценку частот. Эти частоты отделены от 416 повторов механизма выбора структуры.",
        f"В прежних 64 повторах было {int(control.frequency.sum())} выборов сокращённого представления и {len(control)} уникальных сокращённых составов. При новом фиксированном масштабе исходная маска {ro.s} даёт Q95 {pc(ro.q95)} п. п. и C10 {pc(ro.c10)}%. Из {len(other)} альтернатив {int(other.equiv.sum())} прошли совместную проверку максимального расхождения матриц ≤2 п. п. и ARI≥0,98 с исходной маской. Только проверку ARI при старых трёх медоидах прошли {int((other.ari_coarse >= 0.98).sum())}, при новом масштабе — {int((other.ari_detail >= 0.98).sum())}. Максимальная потеря в этом контроле сравнивает два сокращённых представления между собой. Предыдущая потеря 38,16 п. п. относилась к сравнению с полным бюллетенем.",
        tab(
            [
                "Состав в исходных позициях",
                "Выборов в версии 11",
                "ARI к маске при k=3",
                "ARI к маске при новом k",
                "Макс. разность, п. п.",
                "Q95, п. п.",
            ],
            [
                [
                    r.s,
                    int(r.frequency),
                    fmt(r.ari_coarse, 3),
                    fmt(r.ari_detail, 3),
                    pc(r.distance_max),
                    pc(r.q95),
                ]
                for r in control.sort_values(
                    ["frequency", "ari_detail"], ascending=False
                )
                .head(8)
                .itertuples()
            ],
        ),
        "В книге маски каждого проверенного состава расшифрованы до названий строк бюллетеня. Наличие общей суммы голосов не даёт оснований считать входящие в неё партии политически тождественными.",
        "Совпадение агрегатов по отдельным признакам и стабильность числа групп не устанавливают взаимозаменяемость. Одновременная проверка матриц и повторных назначений отделяет наблюдаемую эквивалентность от неустойчивости решения. Эта проверка не идентифицирует причинную модель голосования.",
        "[Протокол направления Б](B_PROTOCOL.md)",
    )
    win = original[original["mode"] == "adaptive"]
    dum = summary[summary.file.astype(int) % 2 == 1]
    rb = base.loc["11"]
    rr = agg[(agg.file == "11") & (agg["mode"] == "joint")].set_index("model")
    fa = fresh[fresh["mode"] == "default"]
    writer(
        "REPORT.md",
        "# Выбор кластерной структуры · версия 12.0-D",
        f"На всех шести президентских массивах новое правило выбрало разбиения с подтверждённым охватом не менее 90% УИК при TV до 10 п. п. На шести думских выбранный C10 равен нулю. Их Q95 снизился с диапазона {pc(dum.q11_B.min())}–{pc(dum.q11_B.max())} до {pc(dum.base_q.min())}–{pc(dum.base_q.max())} п. п. Подтверждённая однородность и фактический Q95 отдельных групп приведены раздельно. Все УИК получили метки.",
        "Причина прежнего укрупнения — последовательное сравнение с уже выбранным простым разбиением. Любое снижение одного из двух ARI или силуэта более чем на 0,02 запрещало дальнейший вариант, даже если его Q95 существенно улучшался. Высокая устойчивость нескольких больших групп могла сохранить вариант с плохой внутренней однородностью. Поэтапное исключение запретов на тех же данных количественно отделяет этот эффект от выбора кластеризатора. [Контролируемый эксперимент](DIAGNOSIS.md)",
        "Новое правило сначала проверяет хорошо разделённые устойчивые масштабы; затем ищет минимальное k, достигающее рабочего охвата среди поддержанных моделей. При недостижимости цели рассматривает 15 и 20 п. п., а при необходимости возвращает обозначенный компромисс. Пороги и последовательность зафиксированы одинаково для всех файлов. [Математика, псевдокод и стоимость](METHOD.md) · [Сравнение подходов и 12 массивов](HISTORICAL.md)",
        f"На 72 новых синтетических файлах хорошо разделённые два и три типа восстановлены по числу групп и составу в {int(((fa.sc <= 2) & (fa.ari > 0.999999)).sum())}/18 случаях. Для неравных групп средний ARI равен {fmt(fa[fa.sc == 3].ari.mean(), 3)}, для слабого контраста — {fmt(fa[fa.sc == 6].ari.mean(), 3)}. На непрерывном градиенте правило выдаёт рабочие метки, а проекционный тест не дал свидетельств мультимодальности в {int((fa[fa.sc == 8].dip_p >= 0.05).sum())}/9 файлах. [Независимая синтетика и сравнение версий](SYNTHETIC.md)",
        f"В Ростовской области на думских выборах полная база выбрала {int(rb.k)} групп, Q95 {pc(rb.q)} п. п., C10 {pc(rb.c10)}%, C20 {pc(rb.c20)}%. В полном повторе структуры средний ARI составил {fmt(rr.loc['hyper', 'ARI'], 3)} для H и {fmt(rr.loc['multi', 'ARI'], 3)} для M. Основной адаптивный отбор подтвердил сокращение на {int(win.reduced.sum())} из 12 исторических файлов. При полном повторе Б в Ростовской области получены частоты сокращения {rostov_text}. [Отбор признаков и контроль Ростова](FEATURES.md)",
        f"На синтетическом слабом контрасте средний ARI к четырём известным типам составил {fmt(fa[fa.sc == 6].ari.mean(), 3)} у нового правила и {fmt(native[(native.version == 'v11') & native.case.str.startswith('6_')].ari.mean(), 3)} у 11.0.1-D. Выигрыш содержательной однородности на реальных файлах сопровождается риском потери слабых типов. Независимую проверку следует оценивать по обеим задачам раздельно.",
        "## Готовность к независимой проверке",
        "Исследовательское ядро пригодно для заранее зарегистрированной независимой оценки как проверяемая гипотеза. На президентских данных достигается рабочий охват, но он сам по себе не устанавливает естественные электоральные типы. На думских массивах требуется отдельно фиксировать несовместимость содержательной цели с исследованными разбиениями. Доказательства математической невозможности нет. Ограниченная сетка, два алгоритма, короткий панельный скрининг устойчивости, чувствительность слабых сигналов и условные блочные границы ограничивают выводы. Числа 80%, 90% и 95% остаются разработческими ориентирами. Ростовские и другие исторические результаты не являются внешней валидацией. Геометрическое направление А версии 11.0.1-D сохранено. Восемь новых реальных массивов остались закрытыми.",
        "[Excel с назначениями УИК](TABLES.xlsx) · [Графики](CURVES.pdf) · [Воспроизведение](RUN.md)",
    )
    sheets = {
        "Итоги": summary,
        "Правила и профили": dec,
        "Исторические версии": prev,
        "Достижимость": coverage_limits,
        "Полная и панельная поддержка": full_support,
        "Назначения УИК": labels,
        "Сетка": grid,
        "Группы сетки": groups,
        "Устойчивость сетки": fixed,
        "Устойчивость групп сетки": read("fixed_groups"),
        "Переходы": read("transitions"),
        "Полный выбор": agg,
        "Повторы структуры": outer,
        "Группы при перевыборе": grepeat,
        "Б основные": original,
        "Признаки и объединения": dictionary,
        "Б синтетика": bs,
        "Б проверка": candidates,
        "Б скрининг": read("B_screen"),
        "Б повторы": replays,
        "Эквивалентность Ростов": control,
        "Разработка": dev,
        "Синтетика 72": fresh,
        "Архивы на новых": native,
        "Ошибки дробления и слияния": pair_errors,
        "Интенсивность": intense,
        "Причины укрупнения": diag,
        "Замены запретов": abl,
        "Влияние сетки и правила": domain,
    }
    with pd.ExcelWriter(
        HERE / "TABLES.xlsx",
        engine="xlsxwriter",
        engine_kwargs={
            "options": {"strings_to_formulas": False, "strings_to_urls": False}
        },
    ) as w:
        for sheet, df in sheets.items():
            df.to_excel(w, sheet_name=sheet, index=False)
            sh = w.sheets[sheet]
            sh.freeze_panes(1, 1)
            sh.autofilter(0, 0, len(df), len(df.columns) - 1)
            for j, col in enumerate(df):
                sh.set_column(
                    j,
                    j,
                    min(
                        45,
                        max(
                            11,
                            len(col) + 1,
                            df[col].head(30).astype(str).str.len().max() + 1,
                        ),
                    ),
                )
    summary.to_csv(HERE / "SUMMARY.csv", index=False)


if __name__ == "__main__":
    main()
