"""Public evidence tables, primary assignments and reproducibility checks."""

from itertools import product
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from model import ROOT, KEYS, old, path, save, select, read, front

NAMES = {
    "01": "Алтайский край, Дума",
    "11": "Ростовская область, Дума",
    "12": "Ростовская область, президент",
}


def summary(tables, key):
    out = path(key)
    load = lambda name: pd.read_csv(out / (name + ".csv"))
    olddir = old.ROOT / "results" / key
    oldf = pd.read_csv(olddir / "features.csv").set_index("j")
    cfg = json.loads((out / "stageA.json").read_text())
    g = load("grid")
    historical = {}
    for s, d in g.groupby("spec"):
        w, comp = select(d)
        historical[s] = dict(algorithm=w.algorithm, k=int(w.k), compromise=bool(comp))
    (out / "lock.json").write_text(json.dumps(historical, indent=2))
    h = load("hold_summary")
    a = load("all_summary")
    both = h[h.passes & (h["mode"] == "adaptive")].merge(
        a[a.passes & (a["mode"] == "adaptive")], on="spec"
    )
    # Grid restricted to declared challenger families. Minimize dimension first.
    dim = lambda s: len(oldf) - len(old.removed(s)) if "_" in s else len(oldf) - 1
    chosen = (
        min(
            both.spec,
            key=lambda s: (
                dim(s),
                -min(
                    a.loc[(a.spec == s) & (a["mode"] == "adaptive"), "hyper"].item(),
                    a.loc[(a.spec == s) & (a["mode"] == "adaptive"), "multi"].item(),
                ),
                s,
            ),
        )
        if len(both)
        else "full"
    )
    best = a.query("mode=='adaptive' and spec==@chosen").iloc[0]
    alg, k = best.algorithm, int(best.k)
    frame, counts, p, names = read(tables, key)
    points = load("all_points").query("spec==@chosen and algorithm==@alg and k==@k")
    main = (
        points.query('model=="hyper"')
        .drop(columns=["model"])
        .rename(columns={"match": "match_hyper", "peer": "peer_hyper"})
    )
    m = points.query('model=="multi"')[["uik", "group", "match", "peer"]].rename(
        columns={"match": "match_multi", "peer": "peer_multi"}
    )
    main = main.merge(m, on=["uik", "group"], validate="one_to_one")
    main = frame[["source_line", "uik", "valid"]].merge(
        main, on="uik", validate="one_to_one"
    )
    assert len(main) == len(p) and main.uik.is_unique and main.group.nunique() == k
    for j in range(len(names)):
        main["p" + str(j + 1)] = p[:, j]
    main["atypical"] = main.own_full_TV > main.groupby("group").own_full_TV.transform(
        "quantile", q=0.95
    )
    save(out / "primary.csv", main)
    groups = load("all_groups").query("spec==@chosen and algorithm==@alg and k==@k")
    reps = groups.query('model=="hyper"').sort_values("group").medoid
    idx = pd.Index(frame.uik).get_indexer(reps)
    assert min(idx) >= 0
    assert chosen == "full" or len(both) > 0
    from scipy.spatial.distance import cdist
    from model import project

    tr, _ = old.split(len(p))
    w = old.reliability_weights(p[tr], counts[tr].sum(1))
    x = project(p, chosen, w)
    D = cdist(x, x[idx], metric="cityblock") / 2
    assert np.allclose(D[np.arange(len(p)), main.group], D.min(1))
    _, gs, *_ = old.quality(old.dist(p), main.group.to_numpy(), idx)
    gs = pd.DataFrame(gs).merge(
        groups.pivot(index="group", columns="model", values="J").rename(
            columns={"hyper": "J_hyper", "multi": "J_multi"}
        ),
        left_on="cluster",
        right_index=True,
    )
    gs["medoid_uik"] = reps.to_numpy()
    gs["profile"] = list(groups.query("model=='hyper'").sort_values("group").profile)
    save(out / "primary_groups.csv", gs)
    result = dict(
        spec=chosen,
        k=k,
        algorithm=alg,
        n=len(p),
        features=len(names),
        names=names,
        compromise=bool(
            cfg["models"][chosen]["compromise"]
            or not best.suitable
            or not h.query("mode=='adaptive' and spec==@chosen").iloc[0].suitable
        ),
    )
    (out / "decision.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    f = load("feature_folds")
    predict = load("prediction")
    isolate = load("isolated_draws")
    stats = []
    for (j, alg_, op), d in f.groupby(["j", "algorithm", "operation"]):
        r = oldf.loc[j]
        pred = predict[(predict.j == j) & (predict.algorithm == alg_)]
        iso = isolate[(isolate.j == j) & (isolate.algorithm == alg_)]
        row = dict(
            j=j,
            name=r.short,
            algorithm=alg_,
            operation=op,
            mean_share=r.share,
            zero=r.zero,
            V=r.variance,
            H_old=r.hyper_var,
            M_old=r.multi_var,
            **{
                m: d[m].mean()
                for m in ["loss", "loss99", "delta_own", "delta_sil", "delta_q95"]
            },
            between=pred.between.mean(),
            within=pred.within.mean(),
            R2_type=1 - pred.sse_type.sum() / pred.null.sum(),
            R2_sub=1 - pred.sse_ridge.sum() / pred.null.sum(),
            R2_pair=1 - pred.sse_pair.sum() / pred.null.sum(),
            R2_reverse=1 - pred.sse_reverse.sum() / pred.reverse_null.sum(),
            partners=",".join(map(str, pred.partner)),
            chosen_action=(
                "сохранить"
                if j - 1 not in old.removed(chosen)
                else "агрегировать" if chosen.startswith("pool") else "исключить"
            )
        )
        n = counts.sum(1)
        hcount = np.maximum(1, np.rint(0.95 * n))
        v = p[:, j - 1] * (1 - p[:, j - 1]) / hcount
        row["M_equal"] = v.mean()
        row["H_equal"] = (v * (n - hcount) / np.maximum(1, n - 1)).mean()
        for model in ["hyper", "multi"]:
            delta = d[model + "_ari"]
            row.update(
                {
                    model + "_delta": delta.mean(),
                    model + "_min": delta.min(),
                    model + "_max": delta.max(),
                    model + "_pos_folds": int((delta > 0).sum()),
                    model + "_peer_delta": d[model + "_peer"].mean(),
                    model + "_J_delta": d[model + "_groupJ"].mean(),
                    model + "_match_delta": d[model + "_retention"].mean(),
                }
            )
            zz = iso[iso.model == model]
            row[model + "_only_1minusARI"] = 1 - zz.ari_only.mean()
            row[model + "_restoration"] = zz.restore.mean()
        guarded = (d.delta_sil >= -0.02) & (d.delta_q95 <= 0.01)
        gains = ((d.hyper_ari >= 0.02) & (d.multi_ari >= -0.02)) | (
            (d.multi_ari >= 0.02) & (d.hyper_ari >= -0.02)
        )
        row["folds_screen"] = int((gains & guarded).sum())
        row["folds_H_primary"] = int(
            ((d.hyper_ari >= 0.02) & (d.multi_ari >= -0.02) & guarded).sum()
        )
        reasons = []
        if not guarded.all():
            reasons.append("на части УИК нарушен допуск силуэта либо Q95")
        if not gains.all():
            reasons.append("выигрыш двухсценарного экрана непостоянен между частями")
        if (gains & guarded).all():
            reasons.append(
                "повторённый поисковый сигнал; оценить фиксированный состав на контроле"
            )
        row["интерпретация"] = ", ".join(reasons)
        stats.append(row)
    stats = pd.DataFrame(stats)
    save(out / "features.csv", stats)
    # Exact common sign flips illustrate search multiplicity on historical development draws.
    z = pd.read_csv(olddir / "discovery_ari.csv").pivot(
        index="rep", columns="spec", values="ari"
    )
    deltas = z.drop(columns="full").sub(z.full, axis=0)
    signs = np.array(list(product([-1, 1], repeat=len(deltas))))
    extreme = (signs @ deltas.to_numpy() / len(deltas)).max(axis=1)
    adj = pd.DataFrame(
        dict(
            spec=deltas.columns,
            delta=deltas.mean().values,
            maxT_p=[np.mean(extreme >= x - 1e-12) for x in deltas.mean()],
            null_max_q95=np.quantile(extreme, 0.95),
            null_max_over02=(extreme >= 0.02).mean(),
        )
    )
    save(out / "multiplicity.csv", adj)
    return result, main, gs, stats


def main(tables):
    sheets = {}
    primary = []
    for key in KEYS:
        out = path(key)
        cfg, pts, gr, stats = summary(tables, key)
        s = cfg["spec"]
        a = pd.read_csv(out / "all_summary.csv")
        r = a.query('spec==@s and mode=="adaptive"').iloc[0].to_dict()
        trials = pd.read_csv(out / "all_repeats.csv")
        times = (
            trials.groupby(["spec", "algorithm", "k", "model"])
            .seconds.agg(["median", "sum", "count"])
            .reset_index()
        )
        save(out / "timings.csv", times)
        selected_ix = set(old.removed(s))
        names = cfg["names"]
        fit_seconds = trials[
            (trials.spec == s)
            & (trials.algorithm == r["algorithm"])
            & (trials.k == r["k"])
        ].seconds.median()
        primary.append(
            dict(
                массив=NAMES[key],
                n=cfg["n"],
                d=cfg["features"],
                composition=s,
                final_columns=len(names)
                - len(selected_ix)
                + int(s.startswith("pool_")),
                kept_names=" | ".join(
                    x for j, x in enumerate(names) if j not in selected_ix
                ),
                dropped_names=(
                    " | ".join(names[j] for j in sorted(selected_ix))
                    if s.startswith("drop_")
                    else ""
                ),
                pooled_names=(
                    " | ".join(names[j] for j in sorted(selected_ix))
                    if s.startswith("pool_")
                    else ""
                ),
                median_repeat_seconds=fit_seconds,
                compromise=cfg["compromise"],
                **r
            )
        )
        pieces = {
            "Признаки": stats,
            "Назначения": pts,
            "Основные группы": gr,
            "Время подгонки": times,
        }
        for sheet, fn in [
            ("Контроль", "hold_summary"),
            ("Весь массив", "all_summary"),
            ("Сетка настройки", "expanded_grid"),
            ("Размер и допуски", "thresholds"),
            ("Повторный выбор", "reselect"),
            ("Точность выбора", "precision"),
            ("Старт", "starts"),
            ("Варианты групп", "all_groups"),
            ("Перебор состава", "multiplicity"),
            ("Почти равные дисперсии", "equal_variance"),
            ("Проверка ковариации", "moments"),
            ("Сравнение с 5.0", "same_seed_v5"),
            ("Фильтр", "prefilter"),
            ("Взаимодействия", "interactions"),
            ("Контроль детализации", "anchors"),
        ]:
            pieces[sheet] = pd.read_csv(out / (fn + ".csv"))
        for sheet, df in pieces.items():
            sheets.setdefault(sheet, []).append(df.assign(массив=NAMES[key]))
    save(ROOT / "PRIMARY.csv", primary)
    sheets = {"Основное решение": [pd.DataFrame(primary)], **sheets}
    sheets["Алтай уровни"] = [pd.read_csv(path("01") / "altai_whole_grid.csv")]
    sheets["Алтай старты"] = [pd.read_csv(path("01") / "multistart.csv")]
    with pd.ExcelWriter(ROOT / "TABLES.xlsx", engine="xlsxwriter") as writer:
        guide = pd.DataFrame(
            [
                (
                    "Единицы",
                    "Расстояния и доли от 0 до 1. В отчёте TV дана в процентных пунктах. Номер группы локален для массива.",
                ),
                (
                    "Два режима",
                    "fixed использует алгоритм и k полной модели. adaptive заново выбирает их для каждого состава.",
                ),
                (
                    "ARI",
                    "hyper и multi — средний ARI двух условных моделей при одинаковом числе голосов. sd — стандартное отклонение, q10/q90 — распределение повторов.",
                ),
                (
                    "Соседи",
                    "peer — средний Jaccard множеств других УИК своего кластера, peerweak — доля со значением <0,5 среди определённых. match — частота сохранения согласованной метки.",
                ),
                (
                    "Группы",
                    "J — лучший Jaccard типа с группами повторной подгонки, отдельные группы могут выбрать одну и ту же альтернативу.",
                ),
                (
                    "Состав",
                    "drop исключает перечисленные номера бюллетеня, pool объединяет их в одну долю, soft уменьшает вес одной доли вдвое. Полный порядок имён дан в decision.json.",
                ),
                (
                    "Абляции",
                    "delta, min, max — средний эффект операции и пределы по трём отдельным наборам УИК, pos_folds — число положительных эффектов.",
                ),
                (
                    "Информативность",
                    "R2_type — прогноз доли типом по другим повторно нормированным долям. R2_pair и R2_reverse — восстановление обоих компонентов по сумме с партнёром из обучения.",
                ),
                (
                    "Шум",
                    "H_equal, M_equal — средние модельные дисперсии; only_1minusARI — сбой при изменении одного баланса; restoration — выигрыш при фиксации изучаемой доли в общем возмущении.",
                ),
                (
                    "Допуски",
                    "suitable — ограничения на разбиение, geometry — допуски относительно полного, gain и noninferior — парная проверка стабильности. passes — совместное прохождение.",
                ),
                (
                    "Время",
                    "В исходных CSV all_repeats и hold_repeats seconds — время подгонки и сравнения после расчёта матрицы расстояний, в секундах.",
                ),
            ],
            columns=["Поле", "Значение"],
        )
        guide.to_excel(writer, sheet_name="Как читать", index=False)
        ws = writer.sheets["Как читать"]
        ws.set_column(0, 0, 24)
        ws.set_column(1, 1, 115)
        for name, df in sheets.items():
            data = pd.concat(df, ignore_index=True)
            if "массив" in data:
                region = data.pop("массив")
                data.insert(0, "массив", region)
            data.to_excel(writer, sheet_name=name, index=False)
            ws = writer.sheets[name]
            ws.freeze_panes(1, 2)
            ws.autofilter(0, 0, len(data), len(data.columns) - 1)
            for i, c in enumerate(data.columns):
                ws.set_column(
                    i,
                    i,
                    min(
                        42, max(12, len(c) + 2, data[c].astype(str).str.len().max() + 1)
                    ),
                )


if __name__ == "__main__":
    main(sys.argv[1])
