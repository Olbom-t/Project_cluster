"""Render readable reports from unrounded numerical exports."""

import json
import numpy as np
import pandas as pd
from assemble import NAMES
from model import ROOT, KEYS, path, front


def tbl(cols, rows):
    return "\n".join(
        [
            "|" + "|".join(cols) + "|",
            "|" + "|".join("---" for _ in cols) + "|",
            *["|" + "|".join(map(str, r)) + "|" for r in rows],
        ]
    )


def main():
    feat = [
        "# По каждому признаку",
        "Первые две оценки R² относятся к прогнозу доли j на УИК вне обучения по типу, построенному на остальных повторно нормированных долях при k = 12. В столбце «пара» указаны R² восстановления двух компонентов по их сумме. Партнёр подбирался на обучающей части каждого разбиения. В остальных столбцах k фиксировано на значении версии 5.0. ΔARI — изменение при удалении. Последний столбец показывает средние изменения ARI при ослаблении веса вдвое и при объединении с партнёром в гипергеометрическом сценарии K-Medoids. Все три операции, оба алгоритма, обе модели и диапазон между частями приведены в книге.",
    ]
    nums = [
        "# Сравнительные результаты этапа А",
        "Q95, средние расстояния до представителя и потери приведены в п. п. L — процент УИК в крупнейшем типе. H/M — средний ARI гипергеометрической и мультиномиальной моделей при одинаковом h. «Слабые соседи» — процент определённых УИК со средним Jaccard окружения <0,5. Границы ARI по повторам, отдельные группы и составы по названиям доступны в книге и CSV.",
    ]
    for key, name in NAMES.items():
        d = path(key)
        feat.append("## " + name)
        stats = pd.read_csv(d / "features.csv")
        rows = []
        for j, f in stats.groupby("j"):
            pick = lambda a, m: f[(f.algorithm == a) & (f.operation == m)].iloc[0]
            med = pick("medoids", "drop")
            hier = pick("hierarchy", "drop")
            rows.append(
                [
                    med["name"],
                    f"{med.R2_type:.2f} / {hier.R2_type:.2f}",
                    f"{med.R2_pair:.2f} / {med.R2_reverse:.2f}",
                    f"{1e4*med.H_equal:.3f} / {1e4*med.M_equal:.3f}",
                    f"{med.hyper_delta:+.3f} / {med.multi_delta:+.3f}",
                    f"{hier.hyper_delta:+.3f} / {hier.multi_delta:+.3f}",
                    f"{100*med.delta_q95:+.2f}",
                    f'{pick("medoids","soft").hyper_delta:+.3f} / {pick("medoids","pool").hyper_delta:+.3f}',
                ]
            )
        feat.append(
            tbl(
                [
                    "Признак",
                    "R² типа, мед. / иер.",
                    "R² пары, j / партнёр",
                    "Модельная дисперсия H/M, п. п.²",
                    "ΔARI удаления, мед. H/M",
                    "ΔARI удаления, иер. H/M",
                    "ΔQ95, мед.",
                    "ΔARI ослабить / объединить",
                ],
                rows,
            )
        )
        nums.append("## " + name)
        cfg = json.loads((d / "stageA.json").read_text())
        feats = stats[["j", "name"]].drop_duplicates().set_index("j").name
        for spec in dict.fromkeys(cfg["families"].values()):
            if "_" in spec:
                ids = [int(x) for x in spec.split("_")[1].split(".")]
                nums.append(
                    "**"
                    + spec
                    + "** — "
                    + ("объединены " if spec.startswith("pool") else "исключены ")
                    + ", ".join(feats.loc[ids])
                    + "."
                )
        all_ = pd.read_csv(d / "all_summary.csv")
        hold = pd.read_csv(d / "hold_summary.csv")
        for mode, title in [
            ("fixed", "Фиксированные алгоритм и k"),
            ("adaptive", "Повторный выбор алгоритма и k для состава"),
        ]:
            nums.append("### " + title)
            rows = []
            for r in all_[all_["mode"] == mode].itertuples():
                h = hold[(hold["mode"] == mode) & (hold.spec == r.spec)].iloc[0]
                rows.append(
                    [
                        r.spec,
                        r.algorithm,
                        r.k,
                        f"{r.min_size}/{r.med_size:g}/{r.max_size}",
                        f"{100*r.largest:.1f}",
                        f"{100*r.own:.2f}",
                        f"{100*r.q95:.2f}",
                        f"{r.sil:.3f}",
                        f"{h.hyper:.3f}/{h.multi:.3f}",
                        f"{r.hyper:.3f}/{r.multi:.3f}",
                        f"{100*r.peerweak_hyper:.1f}/{100*r.peerweak_multi:.1f}",
                        f"{100*r.loss99:.2f}",
                    ]
                )
            nums.append(
                tbl(
                    [
                        "Состав",
                        "Метод",
                        "k",
                        "Размеры min/med/max",
                        "L, %",
                        "До медоида",
                        "Q95",
                        "Силуэт",
                        "ARI контроль H/M",
                        "ARI весь H/M",
                        "Слабые соседи H/M, %",
                        "Q99 потери",
                    ],
                    rows,
                )
            )
        gs = pd.read_csv(d / "primary_groups.csv").sort_values("n", ascending=False)
        rows = []
        for r in gs.head(3).itertuples():
            p = np.array(json.loads(r.profile))
            top = np.argsort(-p)[:3]
            rows.append(
                [
                    r.cluster,
                    r.n,
                    r.medoid_uik,
                    ", ".join(f"{feats.loc[j+1]} {100*p[j]:.1f}%" for j in top),
                    f"{100*r.q90:.1f}",
                    f"{r.J_hyper:.3f}/{r.J_multi:.3f}",
                ]
            )
        nums += [
            "### Три крупнейшие группы испытанного правила",
            tbl(
                [
                    "Тип",
                    "УИК",
                    "Медоид",
                    "Основные доли представителя",
                    "Внутри Q90",
                    "Jaccard H/M",
                ],
                rows,
            ),
        ]
    (ROOT / "FEATURES.md").write_text("\n\n".join(feat) + "\n")
    (ROOT / "COMPARISONS.md").write_text("\n\n".join(nums) + "\n")


def figure():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    d = pd.read_csv(path("01") / "altai_whole_grid.csv")
    d["worst_ari"] = d[["hyper", "multi"]].min(axis=1)
    d["front3"] = front(d, dict(q95=1, largest=1, worst_ari=-1))
    d.to_csv(path("01") / "altai_front.csv", index=False)
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    for alg, color, label in [
        ("medoids", "#266e76", "K-Medoids"),
        ("hierarchy", "#af5834", "Средняя связь + медоиды"),
    ]:
        z = d[d.algorithm == alg]
        a.plot(z.k, 100 * z.largest, marker="o", ms=3, color=color, label=label)
        b.plot(z.k, z.multi, marker="o", ms=3, color=color, label=label)
        b.plot(z.k, z.hyper, linestyle="--", lw=1, color=color)
    a.axhline(40, color="0.5", linestyle=":", lw=1)
    a.set_ylabel("УИК в крупнейшем типе, %")
    a.set_title("Концентрация участков")
    b.set_ylabel("Средний ARI")
    b.set_title("Устойчивость при равном числе голосов")
    b.text(
        0.99,
        0.97,
        "Пунктир — гипергеометрическая модель\nСплошная — мультиномиальная",
        ha="right",
        va="top",
        transform=b.transAxes,
        fontsize=9,
    )
    for ax in (a, b):
        ax.set_xlabel("Число типов")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    a.legend(frameon=False, fontsize=9)
    fig.suptitle("Алтайский край · 1 834 УИК · полный профиль")
    fig.savefig(ROOT / "altai.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
    figure()
