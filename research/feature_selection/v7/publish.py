"""Human-readable companion tables; the CSVs retain unrounded values."""

import json
import numpy as np
import pandas as pd
from resolution import ROOT, P, old

SHORT = [
    "КПРФ",
    "Зелёные",
    "ЛДПР",
    "Новые люди",
    "Единая Россия",
    "Справедливая Россия",
    "Яблоко",
    "Партия роста",
    "РПСС",
    "Коммунисты России",
    "Гражданская платформа",
    "Зелёная альтернатива",
    "Родина",
    "Партия пенсионеров",
]
ALG = {"medoids": "медоиды", "hierarchy": "иерархия"}


def tab(headers, rows):
    return "\n".join(
        [
            "|" + "|".join(headers) + "|",
            "|" + "|".join("---" for _ in headers) + "|",
            *["|" + "|".join(map(str, r)) + "|" for r in rows],
        ]
    )


def write(name, items):
    (ROOT / name).write_text("\n\n".join(items) + "\n")


def f(x, scale=1, nd=3):
    return f"{x*scale:.{nd}f}".replace(".", ",")


def title(r):
    return f"{r.region}, {r.election}"


def duo(r, a, b, scale=1, nd=3):
    return f(r[a], scale, nd) + " / " + f(r[b], scale, nd)


def labels(names):
    return SHORT if len(names) == 14 else [n.split()[0] for n in names]


def publish():
    data = pd.read_csv(ROOT / "SUMMARY.csv", dtype={"id": str})
    results = [
        "# Результаты по 12 отдельным массивам",
        "А — три массива разработки. Б — девять массивов проверки переноса. «Иерархия» означает среднюю связь с назначением к ближайшему медоиду ветви. Все расстояния TV в этом приложении приведены в процентных пунктах. Числа типов относятся к основной разметке на всех допустимых УИК.",
    ]
    results.append("## Основная типология")
    rows = []
    for _, r in data.iterrows():
        rows.append(
            [
                r.id,
                r.stage,
                title(r),
                r.n,
                f"{r.d} / {r.coordinates}",
                ALG[r.algorithm],
                r.k,
                duo(r, "median", "q90", 100, 2) + " / " + f(r.q95, 100, 2),
                f"{int(r.large_n)} ({f(r.largest,100,1)}%)",
                f(r.large_q95, 100, 2),
                duo(r, "outer_J_L_hyper", "outer_J_L_multi"),
                "компромисс" if r.compromise else "прошёл",
            ]
        )
    results.append(
        tab(
            [
                "Код",
                "Этап",
                "Массив",
                "УИК",
                "Признаков до / после",
                "Алгоритм",
                "k",
                "TV med / Q90 / Q95",
                "Крупнейший тип",
                "Q95 в нём",
                "J крупнейшего, перевыбор H/M",
                "Условия",
            ],
            rows,
        )
    )
    results += [
        "## Устойчивость с повторным выбором алгоритма и k",
        "H — гипергеометрическая модель, M — мультиномиальная при том же числе голосов. Колонки с фиксированными параметрами используют 32 реализации. Внешние колонки — 8 реализаций на сценарий, в каждой снова выполнен поиск по всей сетке с 32 внутренними реализациями на сценарий. Доля слабых окружений приведена для внешнего эксперимента.",
    ]
    rows = []
    for _, r in data.iterrows():
        rows.append(
            [
                r.id,
                duo(r, "hyper", "multi"),
                duo(r, "outer_hyper", "outer_multi"),
                f(r.outer_q10_hyper) + "–" + f(r.outer_q90_hyper),
                f(r.outer_q10_multi) + "–" + f(r.outer_q90_multi),
                duo(r, "outer_peerweak_hyper", "outer_peerweak_multi", 100, 1),
                duo(r, "outer_weak_hyper", "outer_weak_multi", 100, 1),
                f"{r.changed_hyper}/8, {r.changed_multi}/8",
                duo(r, "retune_delta_hyper", "retune_delta_multi"),
            ]
        )
    results.append(
        tab(
            [
                "Код",
                "ARI фикс., H/M",
                "ARI перевыбор, H/M",
                "Q10–Q90 ARI H",
                "Q10–Q90 ARI M",
                "Слабые окружения H/M, %",
                "Слабые метки H/M, %",
                "Сменилась настройка H, M",
                "ΔARI перевыбора на тех же внешних шумах, H/M",
            ],
            rows,
        )
    )
    results += [
        "## Подтверждение и ограничения по массивам",
        "Нижняя граница преимущества крупнейшего типа по Q95 над всеми парами рассчитана delete-block-проверкой при неизменных метках. Она показывает чувствительность сравнения к составу УИК. Операционные ограничения выбора и эта дополнительная проверка имеют отдельные колонки.",
    ]
    rows = []
    for _, r in data.iterrows():
        rows.append(
            [
                r.id,
                f(r.global_q95, 100, 2),
                f(r.large_contrast_lower, 100, 2),
                f(r.large_q95_upper, 100, 2),
                "да" if r.large_jack_confirmed else "нет",
                "да" if r.control_suitable else "нет",
                "да" if r.halves_agree else "нет",
                r.status,
            ]
        )
    results.append(
        tab(
            [
                "Код",
                "Q95 всех пар",
                "Нижняя граница разности Q95",
                "Верхняя граница Q95 крупнейшего",
                "Однородность подтв. по блокам",
                "Условия на контроле",
                "Совпали половины настройки",
                "Основание статуса на основной разметке",
            ],
            rows,
        )
    )
    results += [
        "## Исторические соперники",
        "Для 5.0 в основной таблице использованы общие с 7.0 случайные реализации при закреплённых параметрах. На этапе Б перенесена оригинальная процедура выбора детализации по полным долям. Граф 4.0 покрывает часть УИК и даёт отдельную метку. Его показатели относятся только к подтверждённым группам. F5 версии 7.0 — доля близких пар среди всех пар одного типа основной разметки.",
    ]
    rows = []
    for _, r in data.iterrows():
        rows.append(
            [
                r.id,
                ALG[r.v5_algorithm],
                r.v5_k,
                duo(r, "v5_H", "v5_M"),
                f(r.v5_q95, 100, 2),
                int(r.v4_k),
                f"{int(r.v4_covered)} ({f(r.v4_coverage,100,1)}%)",
                f(r.v4_F, 100, 1),
                f(r.v4_worst, 100, 1),
                f(r.F5, 100, 1),
            ]
        )
    results.append(
        tab(
            [
                "Код",
                "Алгоритм 5.0",
                "k 5.0",
                "ARI 5.0 H/M",
                "Q95 5.0",
                "Групп 4.0",
                "Охват 4.0",
                "F5 4.0, %",
                "Худшая группа 4.0 F5, %",
                "F5 7.0, %",
            ],
            rows,
        )
    )
    write("RESULTS.md", results)
    features = [
        "# Решения для каждого варианта голосования",
        "Для каждого признака проверены прямое удаление и объединение с партнёром, выбранным на настройке. R² типа — внеобучающий прогноз доли по типу, построенному на повторно нормированных остальных долях. ΔARI и ΔQ95 относятся к одиночному удалению на контрольной панели при базовых алгоритме и k. Колонки обучения, объединения, обеих моделей дисперсии, числа нулей и ошибки реконструкции доступны в книге. Подтверждающие критерии применялись только к двум зафиксированным соперникам.",
    ]
    reductions = [
        "# Проверка сокращений и альтернативных приоритетов",
        "ΔARI дан относительно полного профиля при сбалансированном выборе. В фиксированном режиме меняются только доли в расстоянии. При адаптивном выборе снова подбираются метод и k. Кандидаты определены на настройке, все таблицы ниже относятся к полной подгонке или указанной контрольной части.",
    ]
    for _, r in data.iterrows():
        out = ROOT / "results" / r.id
        get = lambda n: pd.read_csv(out / (n + ".csv"))
        cfg = json.loads((out / "lock.json").read_text())
        lab = labels(cfg["names"])
        z = get("features")
        title_ = "## " + r.id + " · " + title(r)
        features.append(title_)
        rows = []
        for _, v in z.iterrows():
            ops = v["проверенные_составы"]
            brief = (
                "обе операции уступили при скрининге"
                if ops == "нет"
                else v["основание"]
            )
            rows.append(
                [
                    lab[v.j - 1],
                    lab[v.partner - 1],
                    f(v.type_R2, 1, 2),
                    duo(v, "drop_hold_hyper", "drop_hold_multi"),
                    f(v.drop_delta_q95, 100, 2),
                    v["действие"],
                    brief,
                ]
            )
        features.append(
            tab(
                [
                    "Признак",
                    "Партнёр",
                    "R² типа",
                    "ΔARI удаления H/M",
                    "ΔQ95 удаления",
                    "Действие",
                    "Основание",
                ],
                rows,
            )
        )
        reductions.append(title_)
        groups = get("all_summary")
        hold = get("hold_summary")
        dec = get("decisions")
        rows = []
        for s in cfg["specs"]:
            ids = old.removed(s)
            op = (
                "Полный профиль"
                if s == "full"
                else ("Удалить " if s.startswith("drop") else "Объединить ")
                + ", ".join(lab[i] for i in ids)
            )
            for m in ["fixed", "adaptive"]:
                x = groups[(groups.spec == s) & (groups["mode"] == m)].iloc[0]
                h = hold[(hold.spec == s) & (hold["mode"] == m)].iloc[0]
                rows.append(
                    [
                        op,
                        m,
                        ALG[x.algorithm],
                        x.k,
                        duo(h, "delta_hyper", "delta_multi"),
                        duo(x, "delta_hyper", "delta_multi"),
                        f(x.q95, 100, 2),
                        f(x.loss99, 100, 2),
                        "да" if x.passed and h.passed else "—",
                    ]
                )
        reductions.append(
            tab(
                [
                    "Операция",
                    "Режим",
                    "Метод",
                    "k",
                    "ΔARI контроль H/M",
                    "ΔARI весь H/M",
                    "Q95",
                    "Q99 деформации",
                    "Оба допуска",
                ],
                rows,
            )
        )
        if (out / "priority_modes.csv").exists():
            rows = []
            for _, v in get("priority_modes").iterrows():
                rows.append(
                    [
                        {
                            "balanced": "Баланс",
                            "homogeneity": "Однородность",
                            "stability": "Устойчивость",
                        }[v["mode"]],
                        ALG[v.algorithm],
                        v.k,
                        f(v.q95, 100, 2),
                        duo(v, "hyper", "multi"),
                        f(v.largest, 100, 1),
                        f(v.large_q95, 100, 2),
                    ]
                )
            reductions.append(
                tab(
                    [
                        "Полный профиль, приоритет",
                        "Метод",
                        "k",
                        "Q95",
                        "Фиксированный ARI H/M",
                        "Крупнейшая доля, %",
                        "Внутри неё Q95",
                    ],
                    rows,
                )
            )
    write("FEATURES.md", features)
    write("REDUCTIONS.md", reductions)


if __name__ == "__main__":
    publish()
