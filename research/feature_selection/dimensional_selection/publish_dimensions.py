"""Publish budget-specific compositions, their alternatives, held-out repeats and diagnostics."""

import pandas as pd
from dimension_fit import AREA, HERE, IDS, old, load
from selection_api import fit_counts
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


def describe(mask, names):
    d = len(names)
    s = old.atom(d) if mask == "FULL" else old.spec(mask)

    def parts(block):
        return [j for j in range(d) if block >> j & 1]

    omitted = parts(((1 << d) - 1) ^ sum(s))
    return dict(
        blocks=" | ".join("+".join(str(j + 1) for j in parts(b)) for b in s),
        omitted=", ".join(str(j + 1) for j in omitted),
        ballot=" | ".join(" + ".join(names[j] for j in parts(b)) for b in s),
        omitted_names=" | ".join(names[j] for j in omitted),
    )


def collect(i):
    f, raw, names, _, _ = load(i)
    result = fit_counts(raw, names, archive_id=i)
    ref = (
        pd.read_csv(AREA / "target_tv/tables/Кандидат и база.csv")
        .set_index("file")
        .loc[i, "name"]
    )
    maps = pd.DataFrame(
        [dict(mask=m, **describe(m, names)) for m in result["candidates"]["mask"]]
    )
    out = {}
    for name in [
        "by_dimension",
        "candidates",
        "features",
        "pairs",
        "certificates",
        "comparisons",
        "diagnostics",
        "choice",
        "replays",
    ]:
        data = result[name].copy()
        data["id"] = i
        if name in ["by_dimension", "choice", "candidates"]:
            data = data.merge(maps, on="mask", validate="one_to_one")
        out[name] = data
    out["by_dimension"] = out["by_dimension"].merge(
        result["certificates"][["mask", "cm12", "reason"]], on="mask", how="left"
    )
    out["by_dimension"]["region"] = ref
    out["assignments"] = (
        f[["source_line", "uik"]]
        .copy()
        .assign(
            id=i,
            practical_mask=result["recommendation"],
            recommended=result["labels"],
            production=result["production_labels"],
        )
    )
    folder = HERE / "summaries" / str(i)
    folder.mkdir(exist_ok=True, parents=True)
    for k, data in out.items():
        data.to_csv(folder / (k + ".csv"), index=False)
    print(i, result["recommendation"], flush=True)


def figures(best):
    items = [
        ("q", "Q95 полного TV, п. п.", 100),
        ("c10", "C10, % УИК", 100),
        ("sil", "Силуэт", 1),
        ("unjustified", "Неположительный запас, % УИК", 100),
        ("hold_stab", "Меньший ARI H/M, проверка", 1),
        ("loss", "Максимальная потеря TV, п. п.", 100),
    ]
    with PdfPages(HERE / "Curves.pdf") as pdf:
        for main, title in [(13, "Думские выборы"), (3, "Президентские выборы")]:
            data = (
                best[best.id.isin(best[best.dim == main].id)]
                if main == 13
                else best[~best.id.isin(best[best.dim == 13].id)]
            )
            fig, axes = plt.subplots(2, 3, figsize=(12, 7.8))
            for ax, (field, caption, factor) in zip(axes.ravel(), items):
                for i, g in data.groupby("id"):
                    g = g.sort_values("dim")
                    ax.plot(g.dim, g[field] * factor, ".-", label=str(i), lw=1.5, ms=8)
                ax.set_title(caption, fontsize=11)
                ax.set_xticks(sorted(data.dim.unique()))
                ax.set_xlabel("Размерность")
                ax.grid(axis="y", alpha=0.25)
            handles, leg = axes[0, 0].get_legend_handles_labels()
            fig.legend(
                handles,
                leg,
                loc="upper center",
                ncols=5,
                bbox_to_anchor=(0.5, 0.91),
                title="ID массива",
            )
            fig.suptitle(
                title + " — лучшие найденные составы по бюджетам", fontsize=16, y=0.97
            )
            fig.tight_layout(rect=(0, 0.025, 1, 0.82))
            pdf.savefig(fig)
            plt.close(fig)


def publish():
    folders = [HERE / "summaries" / str(i) for i in IDS]
    out = {
        p.stem: pd.concat(
            [pd.read_csv(f / p.name, dtype={"mask": str}) for f in folders],
            ignore_index=True,
        )
        for p in folders[0].glob("*.csv")
    }
    best = out["by_dimension"]
    best["hold_stab"] = best[["validation_hyper_ari", "validation_multi_ari"]].min(
        axis=1
    )
    best.loc[best["mask"].eq("FULL"), "cm12"] = "полный профиль (контроль)"
    figures(best)
    defaults = best.loc[best.practical_default].copy()
    baseline = best.loc[best["mask"].eq("FULL")].set_index("id")
    for field in ["q", "c10", "sil", "unjustified", "hold_stab"]:
        defaults["delta_" + field] = defaults[field] - defaults.id.map(baseline[field])
    out["recommended"] = defaults[
        [
            "id",
            "region",
            "n",
            "alg",
            "k",
            "dim",
            "blocks",
            "omitted",
            "q",
            "delta_q",
            "c10",
            "delta_c10",
            "sil",
            "delta_sil",
            "unjustified",
            "delta_unjustified",
            "validation_hyper_ari",
            "validation_multi_ari",
            "delta_hold_stab",
            "loss",
            "holdout_count",
            "default_count",
            "holdout_default",
            "cm12",
            "ballot",
            "omitted_names",
        ]
    ]
    # Candidate-wise held-out stability makes simple methods directly comparable at every dimension.
    hold = (
        out["replays"]
        .query("rep>=4")
        .groupby(["id", "dim", "mask", "model"])
        .agg(HM_ARI=("ari", "mean"), J=("J", "mean"), weak=("weak", "mean"))
        .reset_index()
    )
    out["holdout"] = hold
    out["renomination"] = pd.read_csv(HERE / "renomination.csv")
    tables = HERE / "tables"
    tables.mkdir(exist_ok=True)
    titles = {
        "recommended": "Итог по массивам",
        "renomination": "Повторная номинация",
        "by_dimension": "Лучшие по размерности",
        "choice": "Общая рекомендация",
        "candidates": "Все составы",
        "features": "Позиции бюллетеня",
        "pairs": "Совместные эффекты",
        "comparisons": "Сравнения на проверке",
        "certificates": "Строгий допуск",
        "diagnostics": "Диагностика S1 и P1",
        "holdout": "Проверка всех составов",
        "assignments": "Назначения УИК",
        "replays": "Модельные повторы",
    }
    rename = {
        "id": "ID",
        "mask": "Состав (маска)",
        "blocks": "Блоки, позиции",
        "dim": "Размерность",
        "methods": "Источник состава",
        "rank_vector": "Ранги от худшего",
        "practical_default": "Общая рекомендация",
        "winner": "Выбран",
        "q": "Q95",
        "sil": "Силуэт",
        "c10": "C10",
        "loss": "Макс. потеря TV",
        "unjustified": "Доля УИК с неположительным запасом",
        "holdout_count": "Повторный выбор из 12",
        "default_count": "Повторный общий выбор из 12",
        "holdout_winner": "Победитель на объединённой проверке",
        "hold_stab": "Минимум ARI H/M на проверке",
        "interchangeable": "Условная взаимозаменяемость",
        "excess_harm": "Сверхсуммарный вред",
        "joint_harm": "Вред совместного удаления",
        "role": "Интерпретация",
        "reason": "Основание",
        "position": "Позиция",
        "priority": "Порядок сохранения",
    }
    with pd.ExcelWriter(HERE / "Dimensions.xlsx", engine="xlsxwriter") as w:
        for k, title in titles.items():
            df = out[k]
            df.to_csv(tables / (k + ".csv"), index=False)
            df.rename(columns=rename).to_excel(w, sheet_name=title, index=False)
            ws = w.sheets[title]
            ws.freeze_panes(1, 2)
            ws.autofilter(0, 0, len(df), len(df.columns) - 1)
            for j, c in enumerate(df):
                ws.set_column(j, j, min(48, max(12, len(rename.get(c, c)) + 2)))


if __name__ == "__main__":
    import sys

    for i in map(int, sys.argv[1:]):
        collect(i)
    if not sys.argv[1:]:
        publish()
