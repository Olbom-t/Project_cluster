"""Create one primary assignment per precinct, evidence for each feature and release tables."""

import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, cdist
from scipy.stats import t
from resolution import ROOT, P, MODELS, old, read_data, project, eps, write

V4 = pd.read_csv(ROOT.parent / "v4" / "summary.csv", dtype={"id": str}).set_index("id")


def nested_stats(out, s):
    raw = pd.read_csv(out / ("nested_" + s + ".csv"))
    g = pd.read_csv(out / ("nested_groups_" + s + ".csv"))
    pts = pd.read_csv(out / ("nested_points_" + s + ".csv"))
    r = {}
    for m in MODELS:
        a = raw[raw.model == m]
        x = a.ari
        limits = t.ppf(0.975, len(x) - 1) * x.sem()
        r.update(
            {
                "outer_" + m: x.mean(),
                "outer_sd_" + m: x.std(),
                "outer_q10_" + m: x.quantile(0.1),
                "outer_q90_" + m: x.quantile(0.9),
                "outer_lo_" + m: max(-1, x.mean() - limits),
                "outer_hi_" + m: min(1, x.mean() + limits),
                "same_draw_fixed_" + m: a.fixed_on_same_draw.mean(),
                "retune_delta_" + m: a.delta_retuning.mean(),
                "changed_" + m: int(a.changed.sum()),
                "outer_weak_" + m: np.mean(pts["match_" + m] < 0.8),
                "outer_peerweak_" + m: np.mean(pts["peer_" + m].fillna(0) < 0.5),
                "outer_J_L_" + m: g[(g.model == m) & g.largest].J.item(),
                "outer_J_L_low_" + m: g[(g.model == m) & g.largest].Jlow.item(),
            }
        )
    for m in MODELS:
        x = raw.loc[raw.model == m, "delta_retuning"]
        err = t.ppf(0.975, len(x) - 1) * x.sem()
        r["retune_lo_" + m] = x.mean() - err
        r["retune_hi_" + m] = x.mean() + err
        r["outer_median_group_J_" + m] = g.loc[g.model == m, "J"].median()
    confirmed_groups = g.pivot(index="group", columns="model", values="Jlow")
    r["groups_with_confirmed_J"] = int((confirmed_groups.min(axis=1) >= 0.5).sum())
    r["outer_suitable"] = all(
        r["outer_J_L_low_" + m] >= 0.5 and r["outer_peerweak_" + m] <= 0.5
        for m in MODELS
    )
    return r, raw, g, pts


def reason(r):
    why = []
    for field, msg in [
        ("large_compact", "хвост крупнейшего типа"),
        ("large_stable", "устойчивость крупнейшего типа"),
        ("peers_ok", "сохранность окружений"),
        ("geometry", "геометрия относительно полного профиля"),
        ("gain", "выигрыш ARI"),
        ("noninferior", "неухудшение обеих моделей"),
    ]:
        if not r[field]:
            why.append(msg)
    if r.loss99 > 0.02:
        why.append("Q99 деформации >2 п. п.")
    return ", ".join(why)


def compactness(p, y):
    blocks = np.random.default_rng(58811).permutation(len(p)) % 8
    largest = np.bincount(y).argmax()
    vals = []
    tails = []
    # Recompute both quantiles on precisely the same omitted precinct block.
    for j in range(8):
        keep = blocks != j
        total = np.quantile(pdist(p[keep], "cityblock") * 0.5, 0.95)
        lq = np.quantile(pdist(p[keep & (y == largest)], "cityblock") * 0.5, 0.95)
        vals.append(total - lq)
        tails.append(lq)
    se = np.sqrt(7) * np.std(vals)
    se_L = np.sqrt(7) * np.std(tails)
    return se, se_L


def make(tables, key):
    out = ROOT / "results" / key
    cfg = json.loads((out / "lock.json").read_text())
    read = lambda n: pd.read_csv(out / (n + ".csv"))
    a = read("all_summary")
    h = read("hold_summary")
    name = V4.loc[key, "region"] + ", " + V4.loc[key, "election"]
    main = lambda df, s: df[(df["mode"] == "adaptive") & (df.spec == s)].iloc[0]
    cmp = []
    passing = []
    full_outer, full_draws, _, _ = nested_stats(out, "full")
    for s, candidate in cfg["specs"].items():
        hold = main(h, s)
        whole = main(a, s)
        item = dict(
            spec=s,
            algorithm=whole.algorithm,
            k=whole.k,
            training_violations=candidate["training_violations"],
            hold_pass=bool(hold.passed),
            whole_pass=bool(whole.passed),
            hold_reason=reason(hold),
            whole_reason=reason(whole),
        )
        if s != "full" and hold.passed and whole.passed:
            nr, _, _, _ = nested_stats(out, s)
            ok = nr["outer_suitable"] and all(
                nr["outer_" + m] >= full_outer["outer_" + m] - 0.02 for m in MODELS
            )
            if ok:
                passing.append(
                    (
                        len(cfg["names"]) - len(old.removed(s)),
                        -min(hold.hyper, hold.multi),
                        s,
                    )
                )
            item["outer_pass"] = ok
        cmp.append(item)
    chosen = min(passing)[2] if passing else "full"
    comp = pd.DataFrame(cmp)
    comp["chosen"] = comp.spec == chosen
    r = main(a, chosen)
    base = main(a, "full")
    control = main(h, chosen)
    nested, series, J, outer_points = nested_stats(out, chosen)
    points = read("points")
    points = points[
        (points.spec == chosen) & (points.algorithm == r.algorithm) & (points.k == r.k)
    ].reset_index(drop=True)
    groups = read("groups")
    gg = groups[
        (groups.spec == chosen) & (groups.algorithm == r.algorithm) & (groups.k == r.k)
    ]
    firm = (
        gg[gg.model == "hyper"]
        .sort_values("cluster")
        .drop(columns=["model", "J10", "J90"])
        .rename(columns={"J": "J_fixed_hyper"})
    )
    for m in MODELS:
        s = gg[gg.model == m].set_index("cluster")
        firm["J_fixed_" + m] = firm.cluster.map(s.J)
        firm["J_outer_" + m] = firm.cluster.map(J[J.model == m].set_index("group").J)
        firm["outer_J10_" + m] = firm.cluster.map(
            J[J.model == m].set_index("group").J10
        )
        points["outer_peer_" + m] = outer_points["peer_" + m]
        points["outer_match_" + m] = outer_points["match_" + m]
    f, c, p, names = read_data(tables, key)
    assert list(points.uik) == list(f.uik) and points.uik.is_unique
    points.insert(0, "source_line", f.source_line)
    points.insert(2, "valid", c.sum(1))
    points["atypical"] = points.own > points.groupby("group").own.transform(
        "quantile", q=0.95
    )
    for j in range(len(names)):
        points["p" + str(j + 1)] = p[:, j]
    assert len(points) == len(p) and np.array_equal(np.bincount(points.group), firm.n)
    md = pd.Index(f.uik).get_indexer(firm.medoid_uik)
    X = project(p, chosen)
    D = cdist(X, X[md], "cityblock")
    assert np.allclose(D[np.arange(len(p)), points.group], D.min(1))
    compact_se, tail_se = compactness(p, points.group.to_numpy())
    contrast = r.global_q95 - r.large_q95
    compact_lower = contrast - t.ppf(0.95, 7) * compact_se
    tail_upper = r.large_q95 + t.ppf(0.95, 7) * tail_se
    confirmed = compact_lower >= eps(r.global_q95) or tail_upper <= 0.05
    flags = []
    if cfg["specs"][chosen]["training_violations"]:
        flags.append("компромисс при настройке")
    if not r.large_compact:
        flags.append("разброс крупнейшего типа")
    if not r.large_stable:
        flags.append("устойчивость крупнейшего типа при фиксированных параметрах")
    if not r.peers_ok:
        flags.append("окружения при фиксированных параметрах")
    if not nested["outer_suitable"]:
        flags.append("крупнейший тип или окружения при перевыборе")
    oldr = a[a["mode"] == "v5"].iloc[0]
    prev = V4.loc[key]
    selected = cfg["specs"][chosen]
    info = dict(
        id=key,
        stage="A" if key in P["A"] else "Б",
        region=prev.region,
        election=prev.election,
        n=len(c),
        d=len(names),
        coordinates=len(names)
        - len(old.removed(chosen))
        + int(chosen.startswith("pool_")),
        spec=chosen,
        algorithm=r.algorithm,
        k=int(r.k),
        status="; ".join(flags) if flags else "критерии пройдены",
        compromise=bool(flags),
        control_suitable=bool(control.suitable),
        halves_agree=selected["halves"][0] == selected["halves"][1],
        global_q95=r.global_q95,
        large_contrast_lower=compact_lower,
        large_q95_upper=tail_upper,
        large_jack_confirmed=bool(confirmed),
        independently_kept=" | ".join(
            n for j, n in enumerate(names) if j not in old.removed(chosen)
        ),
        removed_or_pooled=" | ".join(names[j] for j in old.removed(chosen)),
        v5_source=(
            "историческая настройка"
            if key in P["A"]
            else "перенос правила полного профиля"
        ),
        v5_algorithm=oldr.algorithm[3:],
        v5_k=int(oldr.k),
        v5_q95=oldr.q95,
        v5_H=oldr.hyper,
        v5_M=oldr.multi,
        v4_k=int(prev.k),
        v4_covered=int(prev.covered),
        v4_coverage=prev.coverage,
        v4_F=prev.F,
        v4_worst=prev.worst,
        **nested
    )
    for col in [
        "q95",
        "median",
        "q90",
        "mean",
        "F5",
        "sil",
        "own",
        "largest",
        "large_n",
        "large_q95",
        "large_q90",
        "large_F5",
        "min_n",
        "median_n",
        "hyper",
        "multi",
        "q10_hyper",
        "q90_hyper",
        "q10_multi",
        "q90_multi",
        "weak_hyper",
        "weak_multi",
        "peerweak_hyper",
        "peerweak_multi",
        "Jmed_hyper",
        "Jmed_multi",
        "large_J_hyper",
        "large_J_multi",
        "large_Jlow_hyper",
        "large_Jlow_multi",
        "loss99",
    ]:
        info[col] = r[col]
    for m in MODELS:
        info["gain_full_" + m] = r[m] - base[m]
    info["delta_full_q95"] = r.q95 - base.q95
    cautions = []
    if not control.suitable:
        cautions.append("структурные условия не перенеслись на контрольную панель")
    if not info["halves_agree"]:
        cautions.append("разные решения в двух половинах настройки")
    if not confirmed:
        cautions.append(
            "недостаточен запас однородности крупнейшей группы при удалении блоков"
        )
    for m in MODELS:
        if nested["retune_hi_" + m] < -0.02:
            cautions.append("потеря ARI после перевыбора в " + m)
    info["limitations_observed"] = (
        "; ".join(cautions)
        or "по перечисленным диагностическим проверкам расхождения не выявлены"
    )
    feature = read("feature_audit")
    for i, v in feature.iterrows():
        selected_ops = [s for s in cfg["specs"] if v.j - 1 in old.removed(s)]
        tested = ", ".join(selected_ops) or "нет"
        action = (
            "объединить"
            if chosen.startswith("pool") and v.j - 1 in old.removed(chosen)
            else "исключить" if v.j - 1 in old.removed(chosen) else "сохранить"
        )
        lines = []
        for s in selected_ops:
            e = comp[comp.spec == s].iloc[0]
            if s == chosen:
                lines.append(s + " прошёл условия.")
            else:
                limits = []
                if e.training_violations:
                    limits.append("ограничения настройки")
                if e.hold_reason:
                    limits.append("контроль — " + e.hold_reason)
                if e.whole_reason:
                    limits.append("весь массив — " + e.whole_reason)
                if not limits:
                    limits.append("внешняя проверка или приоритет другого состава")
                lines.append(s + " (" + "; ".join(limits) + ")")
        if not lines:
            lines.append(
                "Удаление и объединение проверены на скрининге. Другие составы получили приоритет по геометрии и худшему приросту ARI."
            )
        feature.loc[i, "действие"] = action
        feature.loc[i, "проверенные_составы"] = tested
        feature.loc[i, "основание"] = " ".join(lines)
    write(out, "primary", points)
    write(out, "primary_groups", firm)
    write(out, "decisions", comp)
    write(out, "features", feature)
    return info, points, firm, feature, comp, series


def release(tables):
    pieces = {}
    results = []

    def collect(name, key, df):
        df = df.copy()
        df.insert(
            0,
            "массив",
            key + " " + str(V4.loc[key, "region"]) + " " + str(V4.loc[key, "election"]),
        )
        pieces.setdefault(name, []).append(df)

    for key in V4.index:
        out = ROOT / "results" / key
        info, pts, gs, feat, dec, series = make(tables, key)
        results.append(info)
        for sheet, df in [
            ("Основные метки", pts),
            ("Основные группы", gs),
            ("Признаки", feat),
            ("Решения по составам", dec),
            ("Внешние повторы", series),
            ("Режимы на полном профиле", pd.read_csv(out / "priority_modes.csv")),
        ]:
            collect(sheet, key, df)
        for sheet, fn in [
            ("Настройка", "grid"),
            ("Скрининг", "screen"),
            ("Сравнения на контроле", "hold_summary"),
            ("Сравнения на всех УИК", "all_summary"),
            ("Повторы фиксированные", "all_repeats"),
        ]:
            collect(sheet, key, pd.read_csv(out / (fn + ".csv")))
    data = pd.DataFrame(results)
    write(ROOT, "SUMMARY", data)
    pieces = {"Результаты 12 массивов": [data], **pieces}
    status_file = ROOT / "development_7_1" / "STATUS.csv"
    if status_file.is_file():
        pieces["Статус 7.1"] = [pd.read_csv(status_file, dtype={"id": str})]
    pieces["Ростов выбор по панелям"] = [
        pd.read_csv(ROOT / "results" / "12" / "resolution_by_sample.csv")
    ]
    pieces["Ростов размер выборки"] = [
        pd.read_csv(ROOT / "results" / "12" / "size_diagnostic.csv")
    ]
    with pd.ExcelWriter(ROOT / "TABLES.xlsx", engine="xlsxwriter") as w:
        notes = [
            (
                "Основные метки",
                "Одна строка на УИК. Номер группы локален для массива. Все исходные доли p1…pd сохранены.",
            ),
            (
                "Геометрия",
                "В книге значения TV и доли от 0 до 1. В отчёте TV умножена на 100. large_n — численность крупнейшей группы.",
            ),
            (
                "ARI",
                "hyper, multi — средние 32 повторов при фиксированных параметрах. outer_* — восемь полных повторов выбора метода и k, отдельно для каждого сценария.",
            ),
            (
                "Стабильность",
                "weak относится к согласованной метке; peerweak — к Jaccard множества других УИК своего типа. Полностью неопределённые окружения учитываются как слабые.",
            ),
            (
                "Крупнейший тип",
                "large_q95, large_F5 и large_J — хвост TV, доля близких пар и воспроизводимость типа. large_jack_confirmed — отдельная проверка чувствительности его однородности.",
            ),
            (
                "Состав",
                "full — полный профиль, drop — удаляемая доля, pool — номера объединяемых долей. Порядок вариантов бюллетеня дан на листе «Признаки».",
            ),
            (
                "Сравнения",
                "fixed удерживает алгоритм и k полной базы. adaptive повторно выбирает их для состава. v5 — настройка полного профиля версии 5.0 на общих возмущениях.",
            ),
            (
                "Версия 4",
                "v4_coverage, v4_F, v4_worst — охват, общий и худший показатели строгого сходства сертифицированных групп из архива.",
            ),
            (
                "Неопределённость",
                "outer_lo/hi — ориентировочный t-интервал среднего ARI по внешним реализациям; q10/q90 — квантили отдельных повторов. Ни один интервал не измеряет перенос на другие выборы.",
            ),
        ]
        pd.DataFrame(notes, columns=["Раздел", "Пояснение"]).to_excel(
            w, sheet_name="Как читать", index=False
        )
        w.sheets["Как читать"].set_column(0, 0, 22)
        w.sheets["Как читать"].set_column(1, 1, 125)
        for sheet, parts in pieces.items():
            df = pd.concat(parts, ignore_index=True)
            df.to_excel(w, sheet_name=sheet, index=False)
            ws = w.sheets[sheet]
            ws.freeze_panes(1, 2)
            ws.autofilter(0, 0, len(df), len(df.columns) - 1)
            for j, col in enumerate(df):
                width = min(
                    52,
                    max(
                        12,
                        len(col) + 2,
                        df[col].head(250).astype(str).str.len().max() + 1,
                    ),
                )
                ws.set_column(j, j, width)
    print(
        "Total", data.n.sum(), "Stage B", data.query("stage=='Б'").n.sum(), flush=True
    )


if __name__ == "__main__":
    release(sys.argv[1])
