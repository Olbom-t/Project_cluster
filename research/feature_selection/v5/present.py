"""Assemble feature evidence, decisions and primary precinct assignments."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

from confirm import interval
from engine import PROTOCOL, allowed
from engine import ALG, FILES, ROOT, dist, fit, project, read_file, removed, save, split

DUMA = [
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
REGIONS = {"01": "Алтай, Дума", "11": "Ростов, Дума", "12": "Ростов, президент"}


def short_names(scores):
    if (
        len(scores) == 14
        and "КОММУНИСТИЧЕСКАЯ ПАРТИЯ РОССИЙСКОЙ" in scores.name.iloc[0]
        and "ПЕНСИОНЕРОВ" in scores.name.iloc[-1]
    ):
        return DUMA
    if len(scores) == 4 and scores.name.iloc[0].startswith("Даванков"):
        return [name.split()[0] for name in scores.name]
    return list(scores.name)


def spec_text(spec, names):
    idx = removed(spec)
    if spec.startswith("drop_"):
        return "Исключить " + ", ".join(names[j] for j in idx)
    if spec.startswith("pool_"):
        return "В «Остальные» " + ", ".join(names[j] for j in idx)
    return {
        "full": "Полный состав",
        "weighted": "Взвешивание",
        "split": "Вложенное деление",
        "flat_plus": "Плоское k+1",
    }[spec]


def assemble(path, out, legacy=None):
    cfg = json.loads((out / "locked.json").read_text())
    read = lambda tag: pd.read_csv(out / (tag + ".csv"))
    frame, counts, p, names = read_file(path)
    scores = read("scores")
    names_short = short_names(scores)
    assert names == list(scores.name)
    hold, whole = (
        read(phase + "_comparison").set_index("spec") for phase in ["hold", "all"]
    )
    raw = {phase: read(phase + "_repeats") for phase in ["hold", "all"]}
    candidates = []
    for spec in cfg["targets"]:
        row = dict(
            spec=spec, action=spec_text(spec, names_short), dim=whole.loc[spec, "dim"]
        )
        for phase, cmp in [("hold", hold), ("all", whole)]:
            r = cmp.loc[spec]
            draws = (
                raw[phase]
                .query("model=='hyper'")
                .pivot(index="rep", columns="spec", values="ari")
            )
            lo, hi = interval(
                draws[spec] - draws.full, PROTOCOL["familywise_one_sided"] / 3
            )
            row.update(
                {
                    phase + "_lo": lo,
                    phase + "_hi": hi,
                    phase + "_gain": r.hyper_delta,
                    phase + "_multi_gain": r.multi_delta,
                    phase + "_quality": allowed(r, cmp.loc["full"]),
                    phase + "_pass": allowed(r, cmp.loc["full"])
                    and lo > 0
                    and r.hyper_delta >= PROTOCOL["min_ari_gain"]
                    and r.multi_delta >= -PROTOCOL["max_multi_ari_decline"],
                }
            )
        candidates.append(row)
    dec = pd.DataFrame(candidates)
    passing = dec[dec.hold_pass & dec.all_pass].sort_values(
        ["dim", "all_gain"], ascending=[True, False]
    )
    primary = "full" if passing.empty else passing.iloc[0].spec
    dec["primary"] = dec.spec == primary
    save(out / "decisions.csv", dec)
    warnings = []
    for phase, cmp in [("hold", hold), ("all", whole)]:
        chosen = cmp.loc[primary]
        if chosen.giant or chosen.tiny > 0.05:
            warnings.append(phase + ": нарушен критерий размеров групп")
        if chosen.uncertain_hyper > 0.5:
            warnings.append(
                phase + ": у большинства УИК частота совпадения метки ниже 0,8"
            )
        if chosen.largest > 1 / 3:
            warnings.append(phase + ": крупнейший тип объединяет более трети УИК")
    state = dict(
        primary=primary,
        algorithm=cfg["algorithm"],
        k=cfg["k"],
        n=len(frame),
        discovery_compromise=cfg["compromise"],
        diagnostics=warnings,
    )
    (out / "primary.json").write_text(
        json.dumps(state, ensure_ascii=False, indent=2) + "\n"
    )

    for j, row in scores.iterrows():
        spec = f"drop_{row.j}"
        for phase, cmp in [("hold", hold), ("all", whole)]:
            r = cmp.loc[spec]
            for col in [
                "hyper_delta",
                "hyper_lo",
                "hyper_hi",
                "multi_delta",
                "multi_lo",
                "multi_hi",
                "loss",
                "loss99",
                "local",
                "uncertain_hyper",
            ]:
                scores.loc[j, phase + "_" + col] = r[col]
            for col in ["own", "q95", "sil"]:
                scores.loc[j, phase + "_delta_" + col] = r[col] - cmp.loc["full", col]
        evidence = []
        for cmp in (hold, whole):
            r = cmp.loc[spec]
            if r.hyper_delta >= PROTOCOL["min_ari_gain"] and r.hyper_lo > 0:
                evidence.append("выше")
            elif r.hyper_delta <= -PROTOCOL["min_ari_gain"] and r.hyper_hi < 0:
                evidence.append("ниже")
            else:
                evidence.append("неясно")
        scores.loc[j, "при удалении, контроль / весь"] = " / ".join(evidence)
        reasons = []
        if any(
            cmp.loc[spec, "sil"] < cmp.loc["full", "sil"] - 0.02
            for cmp in (hold, whole)
        ):
            reasons.append("снижение разделимости")
        if any(
            cmp.loc[spec, "own"]
            > cmp.loc["full", "own"] + min(0.005, 0.05 * cmp.loc["full", "own"])
            for cmp in (hold, whole)
        ):
            reasons.append("рост расстояния до медоида")
        if any(cmp.loc[spec, "multi_delta"] < -0.02 for cmp in (hold, whole)):
            reasons.append("потеря устойчивости в мультиномиальной модели")
        if evidence != ["выше", "выше"]:
            reasons.append(
                "гипергеометрический выигрыш не воспроизведён на обеих оценках"
            )
        scores.loc[j, "диагностика удаления"] = (
            ", ".join(reasons) or "индивидуальный кандидат на исключение"
        )
        scores.loc[j, "действие"] = (
            ("объединить" if primary.startswith("pool") else "исключить")
            if j in removed(primary)
            else "сохранить"
        )
    # A high R² for reconstructing a large party can coexist with a poor
    # reconstruction of its small partner. Evaluate both at the same split.
    train, _ = split(len(frame))
    z = p[train]
    for i, r in scores.iterrows():
        j, partner = int(r.j) - 1, int(r.partner) - 1
        errors, baseline = 0.0, 0.0
        for learn, test in KFold(4, shuffle=True, random_state=702).split(z):
            m = z[learn][:, [j, partner]].sum(axis=0)
            ratio = m[1] / m.sum() if m.sum() else 0.0
            pred = z[test][:, [j, partner]].sum(axis=1) * ratio
            errors += np.sum((pred - z[test, partner]) ** 2)
            baseline += np.sum((z[test, partner] - z[learn, partner].mean()) ** 2)
        scores.loc[i, "partner_reverse_R2"] = 1 - errors / max(baseline, 1e-15)
    scores.insert(2, "short", names_short)
    save(out / "features.csv", scores)

    opts = read("options").set_index("spec")
    joint = []
    for spec, r in opts.iterrows():
        ids = removed(spec)
        if not spec.startswith("drop_") or len(ids) != 2:
            continue
        a, b = (opts.loc[f"drop_{j+1}"] for j in ids)
        interaction = r.ari - a.ari - b.ari + opts.loc["full", "ari"]
        joint.append(
            dict(
                spec=spec,
                parties=" + ".join(names_short[j] for j in ids),
                delta_pair=r.ari - opts.loc["full", "ari"],
                delta_first=a.ari - opts.loc["full", "ari"],
                delta_second=b.ari - opts.loc["full", "ari"],
                interaction=interaction,
                delta_own=r.own - opts.loc["full", "own"],
                loss99=r.loss99,
            )
        )
    joint = pd.DataFrame(joint)
    save(out / "interactions.csv", joint)

    points = read("all_assignments").query("spec==@primary")
    pts = (
        points.query("model=='hyper'")
        .drop(columns=["model", "spec"])
        .reset_index(drop=True)
    )
    multi = points.query("model=='multi'")
    assert list(pts.uik) == list(frame.uik) == list(multi.uik)
    assert pts.uik.is_unique
    pts = pts.rename(columns={"assignment_probability": "confidence_hyper"})
    pts["confidence_multi"] = multi.assignment_probability.to_numpy()
    pts.insert(0, "source_line", frame.source_line)
    pts["alternative_full_TV"] = pts.own + pts.gap
    pts["uncertain"] = pts.confidence_hyper < PROTOCOL["assignment_confidence"]
    pts["far_within_type"] = pts.own > pts.groupby("cluster").own.transform(
        "quantile", q=0.95
    )
    pts["negative_silhouette"] = pts.silhouette < 0
    if legacy is not None:
        old = pd.read_csv(legacy)
        pts = pts.merge(
            old[["source_line", "uik", "final"]].rename(columns={"final": "strict_v4"}),
            on=["source_line", "uik"],
            how="left",
            validate="one_to_one",
        )
    pts["valid_votes"] = counts.sum(1)
    for j in range(len(names)):
        pts["p" + str(j + 1)] = p[:, j]
    save(out / "primary.csv", pts)

    groups = read("all_groups").query("spec==@primary and model=='hyper'").copy()
    assert groups.n.sum() == len(pts)
    centers = groups.sort_values("cluster").medoid.to_numpy(dtype=int)
    x = project(p, counts.sum(1), primary)
    # Independent check of assignment against each prototype in its own metric.
    from scipy.spatial.distance import cdist

    dis = 0.5 * cdist(x, x[centers], metric="cityblock")
    assert np.allclose(dis[np.arange(len(pts)), pts.cluster], dis.min(axis=1))
    groups["profile"] = ""
    for i, g in groups.iterrows():
        med = p[int(g.medoid)]
        top = np.argsort(-med)[:3]
        groups.loc[i, "profile"] = ", ".join(
            f"{names_short[j]} {100*med[j]:.1f}%" for j in top
        )
    save(out / "primary_groups.csv", groups)

    timings = []
    for spec in cfg["targets"]:
        for alg in ALG:
            seconds = []
            for _ in range(3):
                start = perf_counter()
                fit(dist(project(p, counts.sum(1), spec)), cfg["k"], alg)
                seconds.append(perf_counter() - start)
            timings.append(
                dict(
                    spec=spec,
                    algorithm=alg,
                    k=cfg["k"],
                    median_seconds=np.median(seconds),
                )
            )
    contrasts = []
    for phase in ("hold", "all"):
        for model in ("hyper", "multi"):
            pairs = (
                raw[phase]
                .query("model==@model")
                .pivot(index="rep", columns="spec", values="ari")
            )
            for competitor in cfg["targets"][1:3]:
                change = pairs.weighted - pairs[competitor]
                lower, upper = interval(change, 0.025)
                contrasts.append(
                    dict(
                        stage=phase,
                        model=model,
                        competitor=competitor,
                        delta_weighted_minus_other=change.mean(),
                        lower=lower,
                        upper=upper,
                    )
                )
    contrasts = pd.DataFrame(contrasts)
    save(out / "weights_vs_selection.csv", contrasts)
    save(out / "timings.csv", timings)
    return {
        "Решения": dec,
        "Веса и отбор": contrasts,
        "Признаки": scores,
        "Основные типы": groups,
        "Метки УИК": pts,
        "Весь массив": whole.reset_index(),
        "Контроль": hold.reset_index(),
        "Детализация": read("grid"),
        "Чувствительность": read("sensitivity"),
        "Перенос": read("transport"),
        "Перебор составов": opts.reset_index(),
        "Совместное исключение": joint,
        "Второй алгоритм": read("hold_cross"),
        "Все группы": read("all_groups"),
        "Повторы контроль": raw["hold"],
        "Повторы весь массив": raw["all"],
        "Время": pd.DataFrame(timings),
    }


def main(tables):
    sheets = {}
    features_md = [
        "# А. Информативность, избыточность и вклад каждого признака",
        "Вариации и прогнозирование измерены на настроечной части. Последние четыре числовые колонки относятся к удалению одного признака при фиксированных алгоритме и числе типов. Полные интервалы, обе модели и изменения геометрии приведены в книге, лист «Признаки».",
        "V и E(Vм) даны в квадратных процентных пунктах. R² типа получен на отложенном фолде по остальным долям после повторной нормировки. R² пары оценивает восстановление доли по сумме двух компонентов. «Потеря» — среднее сокращение попарной полудистанции L1 на контрольных УИК в п. п. ΔARI дан относительно полного состава, положительный знак означает выигрыш от удаления.",
    ]
    for key, region in REGIONS.items():
        data = assemble(
            tables / FILES[key],
            ROOT / "results" / key,
            ROOT.parent / "v4" / "results" / key / "assignments.csv",
        )
        for name, df in data.items():
            sheets.setdefault(name, []).append(df.assign(массив=region))
        features_md.extend(
            [
                "## " + region,
                "|Признак|V|E(Vм)|R² типа|Партнёр, R² пары|Потеря|ΔARI гип., контроль|ΔARI гип., весь|ΔARI мульт., весь|Использование и диагностика удаления|",
                "|---|---:|---:|---:|---|---:|---:|---:|---:|---|",
            ]
        )
        for _, r in data["Признаки"].iterrows():
            partner = short_names(data["Признаки"])[int(r.partner) - 1]
            features_md.append(
                f'|{r.short}|{1e4*r.variance:.2f}|{1e4*r.multi_var:.3f}|{r.type_R2:.2f}|{partner}, {r.pair_R2:.2f}|{100*r.hold_loss:.2f}|{r.hold_hyper_delta:+.3f}|{r.all_hyper_delta:+.3f}|{r.all_multi_delta:+.3f}|{r["действие"]}. {r["диагностика удаления"]}|'
            )
        features_md.append("")
    # Keep the tables contiguous while separating prose and headers.
    text = (
        "\n".join(features_md)
        .replace("\n##", "\n\n##")
        .replace("\n|Признак", "\n\n|Признак")
        .replace("\nВариации", "\n\nВариации")
        .replace("\nV и", "\n\nV и")
    )
    (ROOT / "FEATURES.md").write_text(text.rstrip() + "\n")
    with pd.ExcelWriter(ROOT / "TABLES.xlsx", engine="openpyxl") as writer:
        notes = [
            (
                "Массив",
                "Идентификатор УИК и номер типа локальны для массива. Каждая строка листа «Метки УИК» соответствует одному допустимому УИК.",
            ),
            (
                "Единицы",
                "Доли, TV, процентили и частоты от 0 до 1. Умножить на 100 для процентов или процентных пунктов. Дисперсии указаны в квадратах долей.",
            ),
            (
                "spec",
                "full — все доли, drop — номера исключённых, pool — номера объединённых, weighted — веса, split — вложенное деление, flat_plus — плоское k+1. Номера признаков от 1.",
            ),
            (
                "hold / all",
                "Контрольная треть УИК / итоговая повторная подгонка на полном массиве.",
            ),
            (
                "share / zero",
                "Средняя доля голосов и частота нулевого счётчика на настроечных УИК.",
            ),
            (
                "variance / between / within",
                "Наблюдаемая дисперсия признака, межгрупповая и внутригрупповая части для фолдов без исследуемого признака.",
            ),
            (
                "hyper_var / multi_var / weight",
                "Средняя условная дисперсия доли при двух моделях и вес, полученный с мультиномиальной моделью.",
            ),
            (
                "type_R2 / sub_R2",
                "Внеобучающий прогноз по типам и регрессией по повторно нормированным остальным долям.",
            ),
            (
                "partner / pair_R2 / partner_reverse_R2",
                "Лучший партнёр, R² для исходного признака и R² его партнёра при восстановлении по сумме.",
            ),
            (
                "ARI / delta / lo / hi",
                "Средний скорректированный индекс Рэнда, разность с полным составом, парные бутстрэп-границы для средней разности.",
            ),
            (
                "ari10 / ari90",
                "Квантили самих повторов. Модель hyper использует выборку без возвращения, multi — мультиномиальный сценарий.",
            ),
            (
                "own / gap / silhouette (sil)",
                "Полная TV до собственного медоида, запас до альтернативного и силуэт.",
            ),
            (
                "mean / median / q90 / q95 / F5",
                "Полная TV среди пар одной группы; F5 — доля пар в пределах 5 п. п.",
            ),
            (
                "loss / loss99 / local",
                "Среднее и Q99 сокращения попарных расстояний, доля допустимых ближайших соседей с допуском 0,1 п. п.",
            ),
            (
                "confidence / uncertain",
                "Частота сохранения метки после взаимно однозначного согласования групп. uncertain — частота ниже 0,8 в гипергеометрической модели.",
            ),
            (
                "J / J10 / J90",
                "Средний и квантили лучшего сходства Жаккара между данным типом и группами каждого повтора.",
            ),
            (
                "far_within_type / negative_silhouette",
                "Расстояние до медоида выше 95-го процентиля своего типа / силуэт ниже нуля.",
            ),
            (
                "strict_v4 / valid_votes / p1…pd",
                "Дополнительная строгая группа 4.0, число действительных голосов и полный профиль по порядку строк листа «Признаки» для массива.",
            ),
            (
                "hold_pass / all_pass / primary",
                "Прохождение требований улучшения относительно полного состава и итоговый выбор. Полный состав используется по умолчанию.",
            ),
            (
                "timings / seconds",
                "Медиана времени одного обучения двух алгоритмов и отдельно накопленное время индивидуальных операций каждого варианта. Единица — секунда.",
            ),
        ]
        pd.DataFrame(notes, columns=["Поле", "Смысл"]).to_excel(
            writer, sheet_name="Как читать", index=False
        )
        guide = writer.sheets["Как читать"]
        guide.column_dimensions["A"].width = 40
        guide.column_dimensions["B"].width = 115
        for name, parts in sheets.items():
            sheet = pd.concat(parts, ignore_index=True)
            region = sheet.pop("массив")
            sheet.insert(0, "массив", region)
            sheet.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes = "C2"
            ws.auto_filter.ref = ws.dimensions
            for cell in ws[1]:
                cell.fill = PatternFill("solid", fgColor="20495D")
                cell.font = Font(color="FFFFFF", bold=True)
            for j, col in enumerate(sheet, 1):
                width = max(len(col), sheet[col].astype(str).str.len().max())
                ws.column_dimensions[get_column_letter(j)].width = min(
                    55, max(12, width + 2)
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tables", type=Path)
    main(parser.parse_args().tables)
