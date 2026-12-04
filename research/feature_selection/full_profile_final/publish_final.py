"""Summarize paired results and matched archived alternatives without rerunning fits."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
IDS = (2, 3, 5, 6, 7, 10, 14, 16, 17, 19)
ALPHA = 0.05 / 60
FIELDS = ("q", "c10", "sil", "bigq", "worst")


def lower(x):
    return x.mean() - t.ppf(1 - ALPHA, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def tables():
    comparison = []
    intervals = []
    trials = []
    labels = []
    historic = []
    old = pd.read_csv(AREA / "target_tv/tables/Архивные повторы.csv").query("rep<16")
    grid = pd.read_csv(AREA / "target_tv/tables/Сетка кандидатов.csv")
    lf = (
        pd.read_csv(AREA / "local_feature_tv/tables/Четыре варианта.csv")
        .query("mode=='adaptive' and arm=='B'")
        .set_index("file")
    )
    for i in IDS:
        L = (
            pd.read_csv(HERE / "results" / f"labels_{i}.csv")
            .rename(columns={"candidate": "free", "margin_candidate": "margin_free"})
            .assign(id=i)
        )
        A = pd.read_csv(HERE / "anchored" / f"labels_{i}.csv")
        assert np.array_equal(L.source_line, A.source_line) and np.array_equal(
            L.full, A.full
        )
        L["anchored"] = A.candidate
        L["margin_anchored"] = A.margin_candidate
        labels.append(L)
        for directory in ["results", "anchored"]:
            arch = "с опорами" if directory == "anchored" else "свободная"
            r = pd.read_csv(HERE / directory / f"native_{i}.csv").iloc[0].to_dict()
            a = pd.read_csv(HERE / directory / f"repeat_{i}.csv")
            assert len(a) == 32 and not a.duplicated(["model", "rep"]).any()
            assert (
                r["k"]
                == L.full.nunique()
                == L["anchored"].nunique()
                == L.free.nunique()
            )
            trials.append(a.assign(architecture=arch))
            r.update(
                architecture=arch,
                campaign=lf.loc[i, "campaign"],
                path_q=r["base_q"] - r["q"] >= 0.01 - 1e-12
                and r["c10"] - r["base_c10"] >= -0.02 - 1e-12,
                path_c=r["c10"] - r["base_c10"] >= 0.05 - 1e-12
                and r["q"] - r["base_q"] <= 0.01 + 1e-12,
            )
            r["native_gate"] = (
                (r["path_q"] or r["path_c"]) and r["shape"] and r["residue"]
            )
            pc = r["path_c"]
            pq = r["path_q"]
            stable = True
            individual = True
            for m, g in a.groupby("model"):
                assert len(g) == 16
                gains = dict(
                    gain_q=g.base_q - g.q,
                    gain_c=g.c10 - g.base_c10,
                    delta_ari=g.ari - g.base_ari,
                    delta_J=g.J - g.base_J,
                    weak_reduction=g.base_weak - g.weak,
                )
                stats = {
                    f"{k}_{ending}": measure(v)
                    for k, v in gains.items()
                    for ending, measure in [("mean", np.mean), ("lower", lower)]
                }
                sc = (
                    stats["gain_c_mean"] >= 0.05
                    and stats["gain_c_lower"] > 0
                    and stats["gain_q_mean"] >= -0.01
                )
                sq = (
                    stats["gain_q_mean"] >= 0.01
                    and stats["gain_q_lower"] > 0
                    and stats["gain_c_mean"] >= -0.02
                )
                st = (
                    g.ari.mean() >= 0.5
                    and stats["delta_ari_lower"] > -0.02
                    and stats["delta_J_lower"] > -0.02
                )
                individual &= (
                    stats["weak_reduction_mean"] > 0 and stats["delta_ari_mean"] > 0
                )
                pc &= sc
                pq &= sq
                stable &= st
                intervals.append(
                    dict(
                        id=i,
                        architecture=arch,
                        model=m,
                        R=len(g),
                        base_ari=g.base_ari.mean(),
                        ari=g.ari.mean(),
                        base_weak=g.base_weak.mean(),
                        weak=g.weak.mean(),
                        J=g.J.mean(),
                        base_J=g.base_J.mean(),
                        k_changed=int((g.k != r["k"]).sum()),
                        fixed_base_ari=g.fixed_base_ari.mean(),
                        fixed_base_weak=g.fixed_base_weak.mean(),
                        path_q=sq,
                        path_c=sc,
                        stable=st,
                        **stats,
                    )
                )
            r.update(
                repeated_q=pq,
                repeated_c=pc,
                stable=stable,
                better_assignments_and_ARI=individual,
                confirmed=bool(
                    r["native_gate"] and (pc or pq) and stable and individual
                ),
            )
            comparison.append(r)
        k = r["k"]
        opts = grid[(grid.file == i) & (grid.k == k)]
        for _, v in opts.iterrows():
            historic.append(
                dict(
                    id=i,
                    architecture="TV1-" + v.arm,
                    k=k,
                    q=v.q,
                    c10=v.c10,
                    worst=v.worst,
                )
            )
        v = lf.loc[i]
        historic.append(
            dict(id=i, architecture="LF1", k=v.k, **{f: v[f] for f in FIELDS})
        )
        historic.append(
            dict(
                id=i, architecture="12.0-D", k=k, **{f: r["base_" + f] for f in FIELDS}
            )
        )
    diag = old.groupby(["file", "model", "mode"], as_index=False).agg(
        ari=("ari", "mean"),
        J=("peer", "mean"),
        weak=("weak", "mean"),
        same_k=("same_k", "mean"),
        same_alg=("same_alg", "mean"),
    )
    return {
        "quality": pd.DataFrame(comparison),
        "stability": pd.DataFrame(intervals),
        "historical": pd.DataFrame(historic),
        "baseline_diagnosis": diag,
        "repeats": pd.concat(trials),
        "labels": pd.concat(labels),
    }


if __name__ == "__main__":
    out = HERE / "tables"
    out.mkdir(exist_ok=True)
    titles = [
        "Полные профили",
        "Устойчивость",
        "Сравнение при том же k",
        "Причины нестабильности",
        "Парные повторы",
        "Метки УИК",
    ]
    ru = {
        "id": "ID",
        "architecture": "Архитектура",
        "campaign": "Выборы",
        "n": "Число УИК",
        "d": "Число исходных признаков",
        "q": "Q95",
        "base_q": "Q95 контроля",
        "weak": "Доля слабых УИК",
        "base_weak": "Доля слабых у контроля",
        "confirmed": "Подтверждена замена",
        "residue": "Защита групп-потомков",
        "shape": "Неухудшение формы",
        "base_ari": "ARI контроля",
        "native_gate": "Исходный допуск",
        "model": "Модель",
        "margin_nonpositive": "Доля назначений с неположительным запасом, включая одиночки",
        "unrepaired": "Нарушения индивидуальной защиты после проверки",
        "protected_pairs": "Защищённые пары",
        "newly_together": "Из них в одной новой группе",
        "base_sil": "Силуэт контроля",
        "sil": "Силуэт",
        "worst": "Худший групповой Q95",
        "source_line": "Строка источника",
    }
    with pd.ExcelWriter(HERE / "Full_profiles.xlsx", engine="xlsxwriter") as writer:
        for (f, data), title in zip(tables().items(), titles):
            data.to_csv(out / (f + ".csv"), index=False)
            data.rename(columns=ru).to_excel(writer, sheet_name=title, index=False)
            ws = writer.sheets[title]
            ws.freeze_panes(1, 2)
            ws.autofilter(0, 0, len(data), len(data.columns) - 1)
            for j, col in enumerate(data):
                ws.set_column(j, j, min(45, max(13, len(ru.get(col, col)) + 2)))
