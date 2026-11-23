"""Render numerical tables in the order used in the scientific report."""

import json
import pandas as pd
from scipy.stats import spearmanr
from present import REGIONS, ROOT


def table(headers, rows):
    return "\n".join(
        [
            "|" + "|".join(headers) + "|",
            "|" + "|".join(["---"] * len(headers)) + "|",
            *["|" + "|".join(map(str, row)) + "|" for row in rows],
        ]
    )


def main():
    docs = [
        "# Численные результаты по трём массивам",
        "TV и её изменения приведены в процентных пунктах. F5 — процент пар внутри одного типа с полной TV ≤ 5 п. п. Каждая неупорядоченная пара имеет одинаковый вес. Для одиночной группы парная оценка отсутствует. Метки групп начинаются с нуля.",
    ]
    for key, region in REGIONS.items():
        path = ROOT / "results" / key
        read = lambda name: pd.read_csv(path / (name + ".csv"))
        h = read("hold_comparison").set_index("spec")
        a = read("all_comparison").set_index("spec")
        dec = read("decisions")
        cfg = json.loads((path / "locked.json").read_text())
        gr = read("all_groups")
        tr = read("transport").set_index("spec")
        times = read("timings").set_index(["spec", "algorithm"])
        docs += ["## " + region, "### Б. Состав и качество на всём массиве"]
        ids = cfg["targets"]
        labels = ["Полный", "Удаление", "Остальные", "Веса"]
        for label, s in zip(labels, ids):
            docs.append(f'**{label}.** {dec.set_index("spec").loc[s,"action"]}.')
        rows = []
        for label, s in zip(labels, ids):
            r = a.loc[s]
            gg = gr[(gr.spec == s) & (gr.model == "hyper")]
            rows.append(
                [
                    label,
                    f'{int(r["columns"])}/{int(r.dim)}',
                    int(r.k),
                    f"{gg.n.min()}–{gg.n.max()}",
                    f'{100*r["mean"]:.2f} / {100*r["median"]:.2f}',
                    f"{100*r.q90:.2f} / {100*r.q95:.2f}",
                    f"{100*r.F5:.1f}",
                    f"{100*r.own:.2f}",
                    f"{100*r.gap:.2f}",
                    f"{r.sil:.3f}",
                    f"{100*r.loss99:.2f}",
                    f"{100*r.local:.1f}",
                ]
            )
        docs += [
            table(
                [
                    "Вариант",
                    "Координат / размерность",
                    "k",
                    "Размер",
                    "TV сред. / мед.",
                    "Q90 / Q95",
                    "F5, %",
                    "До медоида",
                    "Запас до другого",
                    "Силуэт",
                    "Q99 сжатия",
                    "Локально, %",
                ],
                rows,
            ),
            "### В. Устойчивость, перенос и время",
        ]
        rows = []
        for label, s in zip(labels, ids):
            r = a.loc[s]
            gg = gr[(gr.spec == s) & (gr.model == "hyper")]
            rows.append(
                [
                    label,
                    f'{h.loc[s,"hyper_ari"]:.3f}',
                    f"{r.hyper_ari:.3f} [{r.hyper_ari10:.3f}, {r.hyper_ari90:.3f}]",
                    f"{r.multi_ari:.3f} [{r.multi_ari10:.3f}, {r.multi_ari90:.3f}]",
                    f"{100*r.uncertain_hyper:.1f} / {100*r.uncertain_multi:.1f}",
                    f"{gg.J.min():.2f} / {gg.J.median():.2f} / {gg.J.max():.2f}",
                    f'{tr.loc[s,"transport_ari"]:.3f}',
                    f'{times.loc[(s,"medoids"),"median_seconds"]:.3f} / {times.loc[(s,"hierarchy"),"median_seconds"]:.3f}',
                ]
            )
        docs.append(
            table(
                [
                    "Вариант",
                    "ARI гип., контроль",
                    "ARI гип., весь [Q10, Q90]",
                    "ARI мульт., весь [Q10, Q90]",
                    "Слабых, гип. / мульт., %",
                    "J групп, мин. / мед. / макс.",
                    "ARI переноса",
                    "Секунды, K-Medoids / иерархия",
                ],
                rows,
            )
        )
        docs.append(
            "Сравнение алгоритмов на одних и тех же шести контрольных возмущениях при одинаковом k и составе."
        )
        cross = read("hold_cross")
        reps = read("hold_repeats").query('model=="hyper" and rep<6')
        docs.append(
            table(
                [
                    "Вариант",
                    "ARI K-Medoids",
                    "ARI иерархии",
                    "Силуэт K-Medoids",
                    "Силуэт иерархии",
                ],
                [
                    [
                        l,
                        f"{reps[reps.spec==s].ari.mean():.3f}",
                        f"{cross[cross.spec==s].ari.mean():.3f}",
                        f'{h.loc[s,"sil"]:.3f}',
                        f"{cross[cross.spec==s].sil.dropna().iloc[0]:.3f}",
                    ]
                    for l, s in zip(labels, ids)
                ],
            )
        )
        docs.append("### Г. Уровни детализации")
        ss = read("sensitivity").query("stage=='all'")
        docs.append(
            table(
                [
                    "Предельное отношение к одному медоиду",
                    "Алгоритм",
                    "k",
                    "Самая крупная, %",
                    "До медоида",
                    "Q95 пар",
                    "Силуэт",
                    "ARI гип. / мульт.",
                ],
                [
                    [
                        r.target,
                        r.algorithm,
                        r.k,
                        f"{100*r.largest:.1f}",
                        f"{100*r.own:.2f}",
                        f"{100*r.q95:.2f}",
                        f"{r.sil:.3f}",
                        f"{r.hyper:.3f} / {r.multi:.3f}",
                    ]
                    for r in ss.itertuples()
                ],
            )
        )
        docs.append("### Д. Вложенное деление и плоское разбиение")
        docs.append(
            table(
                [
                    "Разбиение",
                    "k",
                    "До медоида",
                    "Q95 пар",
                    "Силуэт",
                    "ARI гип., контроль",
                    "ARI гип., весь",
                    "ARI мульт., весь",
                ],
                [
                    [
                        l,
                        int(a.loc[s, "k"]),
                        f'{100*a.loc[s,"own"]:.2f}',
                        f'{100*a.loc[s,"q95"]:.2f}',
                        f'{a.loc[s,"sil"]:.3f}',
                        f'{h.loc[s,"hyper_ari"]:.3f}',
                        f'{a.loc[s,"hyper_ari"]:.3f}',
                        f'{a.loc[s,"multi_ari"]:.3f}',
                    ]
                    for l, s in [
                        ("Основная", "full"),
                        ("Вложенное", "split"),
                        ("Плоское", "flat_plus"),
                    ]
                ],
            )
        )
        docs.append("### Профили трёх крупнейших типов")
        gg = read("primary_groups").nlargest(3, "n")
        docs.append(
            table(
                [
                    "Тип",
                    "УИК",
                    "Медоид",
                    "Первые три доли медоида",
                    "Q90 пар, п. п.",
                    "J гип.",
                ],
                [
                    [
                        r.cluster,
                        r.n,
                        r.medoid_uik,
                        r.profile,
                        f"{100*r.q90:.2f}",
                        f"{r.J:.3f}",
                    ]
                    for r in gg.itertuples()
                ],
            )
        )
        features = read("features")
        rho = [
            spearmanr(1 - features.weight, features[s + "_hyper_delta"]).statistic
            for s in ["hold", "all"]
        ]
        docs.append(
            f"Ранговая корреляция доли модельной дисперсии (1−w) с выигрышем ARI от удаления признака равна {rho[0]:.3f} на контроле и {rho[1]:.3f} на всём массиве. Это описательная оценка по {len(features)} взаимозависимым координатам."
        )
    (ROOT / "RESULTS.md").write_text("\n\n".join(docs) + "\n")


if __name__ == "__main__":
    main()
