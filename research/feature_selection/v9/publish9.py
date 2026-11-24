"""Publish numeric results, the dimension curves, and their human-readable ballot mappings."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from search import ROOT, name, atom, groups

R = ROOT / "results"


def allfiles(pattern):
    return pd.concat(
        [
            pd.read_csv(p, dtype={"s": str, "original": str, "key": str})
            for p in sorted(R.glob(pattern))
        ],
        ignore_index=True,
    )


def combined(file):
    records = []
    for key in [f"{i:02}" for i in range(1, 13)]:
        a = pd.read_csv(R / key / (file + ".csv"), dtype={"s": str, "key": str})
        a["key"] = key
        records.append(a)
    return pd.concat(records, ignore_index=True)


def wilson(w, n):
    if not n:
        return np.nan, np.nan
    z = norm.ppf(0.975)
    p = w / n
    c = 1 + z * z / n
    u = (p + z * z / (2 * n)) / c
    e = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / c
    return max(0, u - e), min(1, u + e)


def md(df):
    def val(x):
        if pd.isna(x):
            return "—"
        if isinstance(x, float):
            return f"{x:.3f}".replace(".", ",")
        return str(x).replace("|", "/")

    return "\n".join(
        [
            "|" + "|".join(df.columns) + "|",
            "|" + "|".join("---" for _ in df.columns) + "|",
        ]
        + [
            "|" + "|".join(val(x) for x in row) + "|"
            for row in df.itertuples(index=False, name=None)
        ]
    )


def save_page(n, parts):
    (ROOT / (n + ".md")).write_text(
        "\n\n".join(parts).rstrip() + "\n", encoding="utf-8"
    )


def describe(s, names):
    d = len(names)
    chunks = groups(tuple(map(int, s.split("."))), d)
    kept = [b[0] for b in chunks if len(b) == 1]
    lost = sorted(set(range(1, d + 1)) - set(sum(chunks, [])))
    blocks = [b for b in chunks if len(b) > 1]
    return dict(
        состав=" + ".join(
            "(" + ",".join(map(str, b)) + ")" if len(b) > 1 else str(b[0])
            for b in chunks
        ),
        сохранены=", ".join(names[j - 1] for j in kept),
        исключены=", ".join(names[j - 1] for j in lost),
        блоки=" / ".join(" + ".join(names[j - 1] for j in b) for b in blocks),
        family="прямой"
        if lost
        else (
            "полный"
            if not blocks
            else "остаток"
            if len(blocks) == 1
            else "несколько блоков"
        ),
    )


def decision(row):
    if row["family"] == "полный":
        return "база"
    if not row.gate:
        return "оценка размерности, вне финала"
    why = []
    if not row.geom:
        why.append("верхняя граница ущерба: " + str(row.reason))
    if row.reps < 24:
        why.append("расширенная оценка повторов остановлена по геометрии")
    else:
        for m in ["hyper", "multi"]:
            for prefix in ["lo_", "lo_peer_", "lo_assigned_"]:
                if row[prefix + m] < -0.0200000001:
                    why.append(prefix + m + " ниже −0,02")
    if row.direction == "geometry" and row.loss99 > 0.0200000001:
        why.append("Q99 потери выше 0,02")
    if not row.nominee:
        why.append("не номинирован данным направлением")
    return ", ".join(why) if why else "условия выполнены"


def main():
    configs = combined("decisions")
    metrics = combined("metrics")
    cost = combined("cost")
    curve = combined("curve")
    fin = combined("finals")
    tags = ["key", "s", "alg", "k"]
    # Each row has its own search ranking, full-data measurements and independent confirmation status.
    metrics = metrics.merge(cost, on=tags, validate="one_to_one")
    names = {
        k: json.loads((R / k / "meta.json").read_text())["names"]
        for k in configs.key.unique()
    }
    metrics = pd.concat(
        [
            metrics,
            pd.DataFrame([describe(r.s, names[r.key]) for r in metrics.itertuples()]),
        ],
        axis=1,
    )
    full = metrics[metrics.family == "полный"][tags + ["dim"]]
    extra = pd.concat(
        [
            full.assign(mode=m, direction=g)
            for m in ["fixed", "adaptive"]
            for g in ["geometry", "cluster"]
        ]
    )
    cs = pd.concat([curve, extra], ignore_index=True)
    keys = tags + ["mode", "direction"]
    cs = cs.merge(metrics, on=tags + ["dim"], validate="many_to_one")
    cs = cs.merge(fin[keys].drop_duplicates().assign(nominee=True), on=keys, how="left")
    cs["nominee"] = cs.nominee.eq(True)
    cs["основание"] = cs.apply(decision, axis=1)
    cs.to_csv(ROOT / "DIMENSIONS.csv", index=False)
    chosen = configs.query(
        'mode=="adaptive" and direction=="cluster" and strict==False'
    ).merge(metrics, on=tags + ["dim"], validate="one_to_one")
    orig = pd.read_csv(ROOT.parent / "v7" / "SUMMARY.csv", dtype={"id": str})[
        ["id", "region", "election", "d", "n"]
    ].rename(columns={"id": "key"})
    chosen = chosen.merge(orig, on="key")
    chosen.to_csv(ROOT / "SUMMARY.csv", index=False)
    dim_page = [
        "# Основная кривая по числу независимых координат",
        "Для каждой размерности приведён лучший кандидат настроечной панели в основном режиме. На всех УИК он подогнан заново. Q95 и деформация в процентных пунктах, H и M — средние ARI. В столбце R указано фактическое число реализаций каждой модели. Два повтора дают только ориентир. Числа в составе — исходные номера вариантов бюллетеня, скобки объединяют их в один выходной столбец. Полные названия, исключённые координаты, прочие режимы, эмпирический ранг, показатели информации и времени доступны в DIMENSIONS.csv и книге.",
    ]
    dmain = cs.query('mode=="adaptive" and direction=="cluster"').sort_values(
        ["key", "dim"]
    )
    for r in chosen.itertuples():
        df = dmain[dmain.key == r.key].copy()
        df["Q95"] = 100 * df.Q95
        df["loss99"] = 100 * df.loss99
        dim_page += [
            "## " + r.key + " · " + r.region + ", " + r.election,
            md(
                df[
                    [
                        "dim",
                        "состав",
                        "alg",
                        "k",
                        "Q95",
                        "hyper",
                        "multi",
                        "loss99",
                        "reps",
                        "основание",
                    ]
                ].rename(
                    columns={
                        "dim": "Размерность",
                        "alg": "Алгоритм",
                        "loss99": "Q99 потери",
                        "reps": "R",
                    }
                )
            ),
        ]
    save_page("DIMENSIONS", dim_page)
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.8), sharex=True)
    for ax, (key, g) in zip(
        axes.flat,
        dmain[dmain.key.isin(["01", "03", "05", "07", "09", "11"])].groupby("key"),
    ):
        ax.plot(g.dim, 100 * g.Q95, "o-", ms=3, label="Q95 внутри групп")
        ax.plot(g.dim, 100 * g.loss99, "s--", ms=3, label="Q99 потери расстояний")
        ax.set_title(orig.set_index("key").loc[key, "region"])
        ax.grid(alpha=0.2)
        ax.set_ylim(bottom=0)
    fig.supxlabel("Независимые координаты представления")
    fig.supylabel("Процентные пункты")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", ncol=2)
    fig.tight_layout(rect=[0.03, 0.04, 1, 0.92])
    fig.savefig(ROOT / "dimensions.png", dpi=145)
    plt.close(fig)
    syn = allfiles("synthetic/case_*.csv")
    synmain = syn[syn.method == "9_adaptive_cluster_NI"]
    rows = []
    for (sc, method), g in syn.groupby(["sc", "method"]):
        f = int((~g.full).sum())
        lo, hi = wilson(f, len(g))
        known = g.all_blocks.dropna()
        hits = int(known.astype(float).sum())
        l2, h2 = wilson(hits, len(known))
        rows.append(
            dict(
                sc=sc,
                method=method,
                N=len(g),
                reduced=f,
                reduced_L=lo,
                reduced_U=hi,
                all_targets=hits if len(known) else np.nan,
                targets_L=l2,
                targets_U=h2,
                dim=g.dim.mean(),
                truth=g.truth.mean(),
                H=g.hyper.mean(),
                M=g.multi.mean(),
                q95=g.q95.mean(),
                loss99=g.loss99.mean(),
                parity_ARI=g.parity_truth.mean(),
                injective=g.latent_injective.mean(),
            )
        )
    synth = pd.DataFrame(rows)
    synth.to_csv(ROOT / "SYNTHETIC.csv", index=False)
    sections = [
        "# Синтетические контроли",
        "На условие 12 независимых генераций. Для частот приведены интервалы Уилсона 95%. Тесты по шести методам на одной генерации зависимы. Основные синтетические ARI истины и фиксированные ARI-H/M вычислены раздельно. Восстановление исходного латентного класса не устанавливает сохранения его полной геометрии.",
    ]
    for sc, g in synth.groupby("sc"):
        sections += [
            "## Условие " + str(sc),
            md(
                g[
                    [
                        "method",
                        "reduced",
                        "reduced_L",
                        "reduced_U",
                        "all_targets",
                        "dim",
                        "truth",
                        "H",
                        "M",
                        "q95",
                        "loss99",
                    ]
                ]
            ),
        ]
    save_page("SYNTHETIC", sections)
    outer = allfiles("outer/??.csv")
    osyn = allfiles("outer/S*.csv")
    for a in (outer, osyn):
        a["same_dim"] = a.dim == a.original_dim
    st = combined("strategies")
    strat_rows = []
    for (key, dim), g in st.groupby(["key", "dim"]):
        short = g[g.strategy.str.contains("short")]
        for row in g[g.strategy.str.contains("random_omitted")].itertuples():
            dominated = (
                (short.Q95 <= row.Q95 + 1e-12) & (short.S >= row.S - 1e-12)
            ).any()
            strat_rows.append(
                dict(
                    key=key,
                    dim=dim,
                    s=row.s,
                    not_dominated_by_short=not dominated,
                    beats_all_Q=row.Q95 + 0.01 < short.Q95.min(),
                    beats_all_S=row.S - 0.02 > short.S.max(),
                )
            )
    risk = pd.DataFrame(strat_rows)
    risk.to_csv(R / "risk.csv", index=False)
    variants = (
        allfiles("pool_check/*.csv") if (R / "pool_check").is_dir() else pd.DataFrame()
    )
    pool = variants[variants["mode"].notna()].dropna(axis=1, how="all")
    pool_outer = variants[variants["mode"].isna()].dropna(axis=1, how="all")
    feat = combined("features")
    feat["name"] = [names[r.key][r.j - 1] for r in feat.itertuples()]
    sheets = {
        "Итог 12": chosen,
        "Все размерности": cs,
        "Все финалисты": metrics,
        "Решения по режимам": configs,
        "Оценка признаков": feat,
        "Совместные эффекты": combined("joint"),
        "Пути поиска": combined("search"),
        "Сравнение стратегий": st,
        "Пропуски фильтра": risk,
        "Ранее и сейчас": combined("previous"),
        "Взвешивание": combined("weight"),
        "Группы": combined("groups"),
        "Метки 29743": combined("labels"),
        "Весь выбор на выборах": outer,
        "Синтетика сводка": synth,
        "Синтетика по генерациям": syn,
        "Весь выбор на синтетике": osyn,
        "Номинирование малые d": allfiles("synthetic/proxy_*.csv"),
        "Истинные блоки": pd.read_csv(R / "oracle.csv"),
        "Локальные конкуренты": pd.read_csv(R / "local.csv"),
        "Все укрупнения": pd.read_csv(R / "closure.csv"),
        "Общий список": pool,
        "Общий список повторы": pool_outer,
    }
    notes = pd.DataFrame(
        [
            [
                "Результаты",
                "Числа TV и доли в книге от 0 до 1. Идентификаторы типов локальны для файла.",
            ],
            [
                "Размерность",
                "dim — число независимых координат преобразования, cols — столбцы, affine_rank — выборочный ранг, participation_rank — непрерывная спектральная характеристика.",
            ],
            [
                "Интервалы",
                "upper — верхняя граница парного ущерба, lo — нижняя граница изменения ARI, окружений или совпадения меток.",
            ],
            [
                "Выбор",
                "gate — проверен хотя бы в одном направлении, nominee — финалист именно данного режима; NI — прошли проверки устойчивости, geom — прошли проверки полного качества.",
            ],
            [
                "Поиск",
                "s кодирует непересекающиеся блоки битовыми масками, состав даёт те же блоки номерами бюллетеня. Полные названия приведены рядом.",
            ],
            [
                "УИК",
                "Все исторические массивы разработческие. Восемь новых файлов не открывались.",
            ],
        ],
        columns=["Раздел", "Пояснение"],
    )
    with pd.ExcelWriter(ROOT / "TABLES.xlsx", engine="xlsxwriter") as book:
        for sheet, df in {"Как читать": notes, **sheets}.items():
            df.to_excel(book, sheet_name=sheet, index=False)
            ws = book.sheets[sheet]
            ws.freeze_panes(1, 2)
            ws.autofilter(0, 0, len(df), len(df.columns) - 1)
            for i, col in enumerate(df):
                ws.set_column(
                    i,
                    i,
                    min(
                        68,
                        max(
                            10,
                            len(col) + 2,
                            df[col].head(250).astype(str).str.len().max() + 1,
                        ),
                    ),
                )


if __name__ == "__main__":
    main()
