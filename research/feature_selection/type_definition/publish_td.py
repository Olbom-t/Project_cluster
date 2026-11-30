from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t, beta
from td1_runs import HERE, OUT, DEV, read
from zipfile import ZipFile
from io import BytesIO


def cat(pattern):
    return pd.concat(
        [read(path) for path in sorted(OUT.glob(pattern))], ignore_index=True
    )


def ci(x, alpha=0.05, one=False):
    a = pd.Series(x).dropna()
    if len(a) < 2:
        return (np.nan,) * 3
    mu = a.mean()
    e = t.ppf(1 - alpha / (1 if one else 2), len(a) - 1) * a.std() / np.sqrt(len(a))
    return mu, mu - e, mu + e


def tables():
    native = cat("real/*/native.csv").sort_values("file")
    outer = cat("real/*/*_*.csv")
    synt = cat("synthetic/*.csv")
    split = read(HERE / "SPLIT.csv")
    native = native.merge(split[["ID", "name"]], left_on="file", right_on="ID").drop(
        columns="ID"
    )

    def simple_name(s):
        return (
            s.replace("город ", "")
            .replace(".csv", "")
            .replace("_", " · ")
            .replace(" · дума", " · Дума")
        )

    native["name"] = native.name.map(simple_name)
    base = synt[synt.role == "full"]
    fields = ["ARI_known", "ARI_auto", "J_auto", "J_known", "q", "c10", "loss"]
    g = synt.merge(
        base[["sc", "n", "rep", *fields]],
        on=["sc", "n", "rep"],
        suffixes=("", "_full"),
        validate="many_to_one",
    )
    for k in fields:
        g["D_" + k] = g[k] - g[k + "_full"]
    a = g[g.role == "TD1"]
    systems = []
    for (n, sc), v in a.groupby(["n", "sc"]):
        r = dict(
            n=n,
            sc=sc,
            scenario=v.scenario.iloc[0],
            files=len(v),
            reference=v.reference.sum(),
            nominated=v.dev_delta.count(),
            reduced=v.reduced.sum(),
            type_gain=(v.status == "type_gain").sum(),
            geometry=(v.status == "geometry").sum(),
            maxloss=v.loss.max(),
            max_reconstruction=v.loc[v.reduced, "nom_rec"].max()
            if v.reduced.any()
            else 0,
            ARI_known=v.ARI_known.mean(),
            ARI_auto=v.ARI_auto.mean(),
            J_auto=v.J_auto.mean(),
            U=v.U.mean(),
            U_same=v.same_U.mean(),
            c10=v.c10.mean(),
            q=v.q.mean(),
        )
        for k in fields[:4]:
            mu, lo, hi = ci(
                v["D_" + k],
                0.05 / 4 if n == 100 and sc in (3, 5) and k.startswith("ARI") else 0.05,
            )
            r["D_" + k] = mu
            r["lo_" + k] = lo
            r["hi_" + k] = hi
        systems.append(r)
    statistics = pd.DataFrame(systems)
    real = []
    for (i, m), v in outer.groupby(["file", "model"]):
        mu, lo, hi = ci(v.ARI)
        dm, dl, dh = ci(v.ARI - v.base_ARI)
        real.append(
            dict(
                file=i,
                model=m,
                R=len(v),
                ARI=mu,
                low=lo,
                high=hi,
                delta_ARI=dm,
                delta_low=dl,
                delta_high=dh,
                same_mask=v.same.mean(),
                same_nom=v.same_nom.mean(),
                same_structure=v.same_structure.mean(),
                references=v.reference.sum(),
                reductions=v.reduced.sum(),
            )
        )
    stability = pd.DataFrame(real)
    for m in ("hyper", "multi"):
        add = (
            stability.query("model==@m")[
                ["file", "ARI", "same_structure", "same_mask", "delta_ARI"]
            ]
            .set_index("file")
            .add_suffix("_" + m)
        )
        native = native.join(add, on="file")
    common = g.query("n==100 and rep<4")
    comps = (
        common.groupby("role")
        .agg(
            files=("rep", "size"),
            discrete=("ARI_auto", "count"),
            reduced=("reduced", "sum"),
            ARI_known=("ARI_known", "mean"),
            D_known=("D_ARI_known", "mean"),
            ARI_auto=("ARI_auto", "mean"),
            D_auto=("D_ARI_auto", "mean"),
            C10=("c10", "mean"),
            TVloss=("loss", "mean"),
        )
        .reset_index()
    )
    pairmethods = (
        common.groupby(["sc", "role"])
        .agg(
            files=("rep", "count"),
            reduced=("reduced", "sum"),
            D_known=("D_ARI_known", "mean"),
            D_auto=("D_ARI_auto", "mean"),
            J_auto=("J_auto", "mean"),
            C10=("c10", "mean"),
        )
        .reset_index()
    )
    latent = read(OUT / "audit/latent.csv")
    basel = latent.query("role=='full'")
    diag = latent.merge(
        basel[["n", "sc", "rep", "ARI_known", "ARI_auto", "mse"]],
        on=["n", "sc", "rep"],
        suffixes=("", "_full"),
    )
    for field in ["ARI_known", "ARI_auto", "mse"]:
        diag["D_" + field] = diag[field] - diag[field + "_full"]
    oracles = []
    for (n, sc, role), v in diag.groupby(["n", "sc", "role"]):
        r = dict(
            n=n,
            sc=sc,
            role=role,
            files=len(v),
            mse=v.mse.mean(),
            obs_mse=v.obs_mse.mean(),
        )
        for k in ["ARI_known", "ARI_auto", "mse"]:
            r["D_" + k], r["low_" + k], r["high_" + k] = ci(v["D_" + k])
        oracles.append(r)
    views = read(OUT / "audit/views.csv")
    circular = (
        views.groupby(["n", "sc", "view"])
        .agg(
            files=("rep", "size"),
            evaluated=("U_independent", "count"),
            leaves=("k_reference", "mean"),
            ARI_model=("independent_ARI", "mean"),
            fine=("true_ARI", "mean"),
            coarse=("coarse_ARI", "mean"),
            worst_J=("worst_J", "mean"),
            U_same=("U_same", "mean"),
            U_independent=("U_independent", "mean"),
        )
        .reset_index()
    )
    hypotheses = []
    for sc in (3, 5):
        for k in ("known", "auto"):
            v = a[(a.sc == sc) & (a.n == 100)]["D_ARI_" + k]
            mu, lo, hi = ci(v, 0.05 / 4)
            hypotheses.append(
                dict(
                    sc=sc,
                    endpoint="ΔARI " + k,
                    R=len(v),
                    estimate=mu,
                    lower=lo,
                    upper=hi,
                    pass_rule=lo > 0 and mu >= 0.02,
                    condition="нижняя >0 и средний ≥0,02",
                    constant=v.nunique() == 1,
                )
            )
    for sc in (10, 13):
        for name in ("D_ARI_auto", "D_J_auto"):
            v = a.query("sc==@sc and n==100")[name]
            mu, lo, _ = ci(v, 0.05, one=True)
            hypotheses.append(
                dict(
                    sc=sc,
                    endpoint=name,
                    R=len(v),
                    estimate=mu,
                    lower=lo,
                    upper=np.nan,
                    pass_rule=lo >= -0.02,
                    condition="нижняя ≥−0,02; только в проверенной серии",
                    constant=v.nunique() == 1,
                )
            )
    v = a.query("sc==14 and n==100")
    pos = int(v.reference.sum())
    upper = beta.ppf(0.95, pos + 1, len(v) - pos)
    hypotheses.append(
        dict(
            sc=14,
            endpoint="ложное разделение",
            R=len(v),
            estimate=pos / len(v),
            upper=upper,
            lower=0,
            pass_rule=upper <= 0.10,
            condition="точная верхняя ≤0,10",
            constant=True,
        )
    )
    with ZipFile(HERE / "MACRO_ARCHIVE.zip") as z:
        pilot = pd.concat(
            [
                pd.read_csv(BytesIO(z.read(path)))
                for path in z.namelist()
                if path.startswith("results/synthetic/")
            ]
        )
    pilot = (
        pilot.query("role=='TD1'")
        .groupby(["n", "sc"])
        .agg(
            files=("rep", "size"),
            reduced=("reduced", "sum"),
            reference=("reference", "sum"),
        )
        .reset_index()
    )
    dictionary = pd.DataFrame(
        [
            (
                "s; nom",
                "Выбранный состав и номинант в исходном порядке. Каждое число — битовая маска одного блока. Например 24=8+16 объединяет позиции 4 и 5. Отсутствующий бит означает пропуск.",
            ),
            (
                "n; d; dim",
                "УИК; исходные позиции; число независимых координат после проекции. Абсолютные голоса не взвешивают УИК.",
            ),
            (
                "U; same_U; delta; worst",
                "Равновзвешенное по УИК U на разных половинах; на той же половине; ΔU к полному; худший ΔU по референтным группам. Пропуски означают отсутствие пригодного эталона или номинанта.",
            ),
            (
                "reference; folds; leaves",
                "Эталон прошёл проверку на отложенных УИК; число пригодных разработческих блоков из трёх; число листьев дерева на всей разработке.",
            ),
            (
                "q; c5/c10/c15/c20",
                "Q95 внутригрупповых пар в полном TV и доли УИК в группах с защищённой верхней границей Q95 не выше заданного порога. TV и доли на шкале 0–1.",
            ),
            (
                "same_structure; same_mask",
                "Совпадение одновременно по алгоритму и k; точное совпадение состава с исходным файлом.",
            ),
            (
                "J_auto/J_known",
                "Минимум по истинным типам от максимального по полученным группам Жаккара. Режим штатного k или известного k.",
            ),
            (
                "D_*; low/high",
                "Парная разность к полному профилю; границы по независимым реализациям или модельным повторам. Для четырёх первичных сравнений поправка Бонферрони.",
            ),
            (
                "loss; maxloss; reconstruction",
                "Наибольшая потеря исходного TV на всех парах; reconstruction — наибольшая ошибка четырёхблочного восстановления в TV.",
            ),
            (
                "B; W; noise",
                "Межгрупповая, внутригрупповая и модельная компоненты дисперсии проверочной доли. Пропуск отражает невозможность идентификации по этим данным.",
            ),
            (
                "primary; full",
                "Основная описательная группа и группа 12.0-D. Нумерация локальная в файле. source_line задаёт исходную строку.",
            ),
            (
                "12D_B; A; LG1; risk; laplacian",
                "Штатный Б; геометрический A; локальный допуск LG1; минимизатор квадратичного риска; слияние по графу Лапласа. Для четырёх альтернатив оценивается выбранное представление перед возможным вторичным допуском Б.",
            ),
            (
                "nominee; TD1",
                "Диагностический номинант до допуска; итоговое представление. Отказ возвращает полный профиль.",
            ),
            (
                "seconds; seconds_file",
                "Машинно-зависимое время задачи в секундах. Для синтетики не суммировать по ролям одного файла.",
            ),
            (
                "type_gain; geometry",
                "Кандидат прошёл защиту и подтверждён по типовой полезности или по близости геометрии; независимая оценка истинных типов доступна только в синтетике.",
            ),
        ],
        columns=["поле", "значение"],
    )
    return {
        "Как читать": dictionary,
        "Выбор 10": split,
        "Реальные кампании": native,
        "Устойчивость": stability,
        "Синтетика": statistics,
        "Гипотезы": pd.DataFrame(hypotheses),
        "Сравнение методов": comps,
        "Методы по условиям": pairmethods,
        "Оракул и латентные доли": pd.DataFrame(oracles),
        "Независимые счётчики": circular,
        "Роли реальных признаков": read(OUT / "audit/real_variance.csv"),
        "Блоки реальных признаков": cat("real/*/columns.csv"),
        "Типовые вклады": cat("synthetic_features/*.csv"),
        "Совместные эффекты": cat("synthetic_pairs/*.csv"),
        "Модельные повторы": outer,
        "Синтетика по файлам": g,
        "Проверка целей": diag,
        "Виды по файлам": views,
        "Основные метки": cat("real/*/labels.csv"),
        "Первая серия": pilot,
    }


def save(tables):
    dest = HERE / "tables"
    dest.mkdir(exist_ok=True)
    with pd.ExcelWriter(
        HERE / "TD1.xlsx",
        engine="xlsxwriter",
        engine_kwargs={
            "options": {"strings_to_urls": False, "strings_to_formulas": False}
        },
    ) as writer:
        for sheet, tab in tables.items():
            tab.to_csv(dest / (sheet + ".csv"), index=False)
            tab.to_excel(writer, sheet_name=sheet, index=False)
            ws = writer.sheets[sheet]
            ws.freeze_panes(1, 2 if len(tab.columns) > 5 else 1)
            ws.autofilter(0, 0, len(tab), len(tab.columns) - 1)
            for i, col in enumerate(tab):
                width = max(
                    len(col) + 2,
                    int(tab[col].astype(str).str.len().head(500).quantile(0.95)) + 2,
                )
                ws.set_column(i, i, min(max(10, width), 70))


if __name__ == "__main__":
    save(tables())
