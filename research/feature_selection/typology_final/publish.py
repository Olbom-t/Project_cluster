"""Publish the deployed typologies and keep experimental outputs separately identifiable."""

import numpy as np
import pandas as pd
from assessment import collect
from study import HERE, AREA, IDS, load, real_dir
from explanation import decompose


def publish():
    tables, policy = collect()
    grids = []
    groups = []
    profiles = []
    labels = []
    effect = []
    summary = []
    contribution = []
    for i in IDS:
        f, x, names, *_ = load(i)
        mode = policy["president" if len(names) == 4 else "duma"]["primary"]
        g = tables["groups"].query("id==@i and arm==@mode").copy()
        pr = tables["profiles"].query("id==@i and arm==@mode")
        a = (
            tables["assignments"]
            .query("id==@i and arm==@mode")
            .reset_index(drop=True)
            .copy()
        )
        np.testing.assert_array_equal(a.source_line, f.source_line)
        c = decompose(x, a.group.to_numpy() - 1, names)
        scores = c[names]
        np.testing.assert_allclose(scores.sum(1, min_count=1), a.margin, atol=2e-12)
        a["rival"] = c.rival
        strongest = scores.fillna(0).to_numpy().argmax(axis=1)
        vals = scores.to_numpy()[np.arange(len(a)), strongest]
        a["support_position"] = np.where(vals > 0, strongest + 1, 0)
        a["support"] = np.where(vals > 0, vals, np.nan)
        vals = scores.fillna(0).to_numpy()
        for j, name in enumerate(names):
            effect.append(
                dict(
                    id=i,
                    position=j + 1,
                    feature=name,
                    mean_support=scores[name].mean(),
                    mean_absolute=scores[name].abs().mean(),
                    strongest=int((a.support_position == j + 1).sum()),
                )
            )
        ec = scores.copy()
        ec.columns = ["position_" + str(j + 1) for j in range(len(names))]
        contribution.append(pd.concat([a[["id", "source_line", "uik"]], ec], axis=1))
        refdir = real_dir(i)
        ref = (
            pd.read_csv(refdir / f"decisions/{i:02}.csv")
            .query("mode=='default'")
            .iloc[0]
        )
        grid = pd.read_csv(refdir / f"grid/{i:02}.csv")
        grids.append(
            grid.assign(id=i, chosen=(grid.alg == ref.alg) & (grid.k == ref.k))
        )
        summary.append(
            dict(
                id=i,
                n=len(x),
                k=len(g),
                control_reason=ref.reason,
                minimum_group=int(g.n.min()),
                largest_share=g.share.max(),
                singleton=int((g.n == 1).sum()),
                median_centre_gap=g.centre_tv.median(),
                weak_groups_H=int((g.J_H < 0.5).sum()),
                weak_groups_M=int((g.J_M < 0.5).sum()),
                election="президент" if len(names) == 4 else "Дума",
                profile="полный",
            )
        )
        groups.append(g)
        profiles.append(pr)
        labels.append(a)
    out = {
        "deployment": pd.DataFrame(summary),
        "groups": pd.concat(groups),
        "profiles": pd.concat(profiles),
        "labels": pd.concat(labels),
        "effects": pd.DataFrame(effect),
        "contribution": pd.concat(contribution),
        "comparison": tables["summary"],
        "gates": tables["decisions"],
        "matched_k": tables["matched"],
        "paired": tables["intervals"],
        "replays": tables["replays"],
        "splits": tables["splits"],
        "conditional": tables["interactions"],
    }
    perf = pd.read_csv(AREA / "dimensional_selection/tables/recommended.csv")
    out["equal_k_native"] = tables["equal_k_native"]
    out["equal_k_replays"] = tables["equal_k_replays"]
    out["equal_k_intervals"] = tables["equal_k_intervals"]
    out["previous_practical"] = perf[
        [
            "id",
            "region",
            "alg",
            "k",
            "dim",
            "q",
            "c10",
            "sil",
            "unjustified",
            "validation_hyper_ari",
            "validation_multi_ari",
            "default_count",
            "cm12",
        ]
    ]
    out["certification"] = pd.read_csv(
        AREA / "dimensional_selection/tables/certificates.csv"
    )
    out["geometric_family"] = pd.read_csv(AREA / "exhaustive_a/summary.csv").query(
        "id in @IDS"
    )
    dest = HERE / "final"
    dest.mkdir(exist_ok=True)
    out["control_grid"] = pd.concat(grids, ignore_index=True)
    titles = [
        "Основная типология",
        "Группы",
        "Полные профили",
        "Назначения УИК",
        "Вклад признаков",
        "Вклад по УИК",
        "Сравнение",
        "Проверка условий",
        "При общем k",
        "Парные границы",
        "Повторы",
        "Разрезы дерева",
        "Условные вклады",
        "Контрольное k",
        "Повторы контрольного k",
        "Границы контрольного k",
        "Рекомендации a18d560b",
        "Сертификаты CM",
        "Полный поиск GA1",
        "Выбор числа групп",
    ]
    with pd.ExcelWriter(HERE / "Typology.xlsx", engine="xlsxwriter") as w:
        for (k, data), title in zip(out.items(), titles, strict=True):
            data.to_csv(dest / (k + ".csv"), index=False)
            frame = data[["id", *[col for col in data if col != "id"]]]
            frame.to_excel(w, sheet_name=title, index=False)
            ws = w.sheets[title]
            ws.freeze_panes(1, 2)
            ws.autofilter(0, 0, len(frame), len(frame.columns) - 1)
            for j, col in enumerate(frame):
                ws.set_column(
                    j,
                    j,
                    min(
                        65,
                        max(
                            12,
                            len(col) + 2,
                            int(frame[col].astype(str).str.len().quantile(0.8)) + 2,
                        ),
                    ),
                )
    return out


if __name__ == "__main__":
    publish()
