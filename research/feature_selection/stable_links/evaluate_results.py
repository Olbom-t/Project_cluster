"""Frozen decisions and additional descriptive comparisons for adjusted Jaccard."""

import json
import numpy as np
import pandas as pd
from scipy.stats import t
from ensemble import HERE, OUT, IDS, load, old
from expand import dimension
from publish_dimensions import describe
from assessment import assess, DUMA


def calculate():
    summary = []
    gates = []
    bounds = []
    tables = {}
    strata = []
    features = []
    for i in IDS:
        p = OUT / str(i)
        data = {
            f: pd.read_csv(p / (f + ".csv"), dtype={"mask": str})
            for f in ["native", "outer", "assignments", "cores", "groups", "profiles"]
        }
        for f, df in data.items():
            tables.setdefault(f, []).append(df.assign(id=i))
        n = data["native"].set_index("arm")
        r = data["outer"]
        assert (
            len(r) == len(n) * 24
            and r.groupby(["model", "rep"]).k.nunique().eq(1).all()
        )
        assert n.k.nunique() == 1
        _, _, names, *_ = load(i)
        for arm, a in n.iterrows():
            blocks = (
                old.atom(len(names)) if a["mask"] == "FULL" else old.spec(a["mask"])
            )
            features.append(
                dict(
                    id=i,
                    arm=arm,
                    mask=a["mask"],
                    dimension=dimension(blocks, len(names)),
                    **describe(a["mask"], names),
                )
            )
            d = r[r.arm == arm]
            row = dict(
                id=i,
                arm=arm,
                **a.to_dict(),
                same_k=float((d.k == a.k).mean()),
                same_mask=(d["mask"] == a["mask"]).mean(),
                reduced_frequency=(d["mask"] != "FULL").mean(),
            )
            for m, sub in d.groupby("model"):
                for col in [
                    "q",
                    "c10",
                    "sil",
                    "unjustified",
                    "worst",
                    "ari",
                    "weak",
                    "J",
                    "moved",
                    "core_rows",
                ]:
                    row[m + "_" + col] = sub[col].mean()
            summary.append(row)
        contrasts = [("joint", "control"), ("links_full", "control")]
        if i in DUMA:
            contrasts += [
                ("joint", "links_full"),
                ("archive", "links_full"),
                ("mass", "links_full"),
                ("variance", "links_full"),
                ("archive", "mass"),
                ("archive", "variance"),
            ]
        for a, b in contrasts:
            row, iv = assess(n, r, a, b)
            gates.append(dict(id=i, **row))
            for m, sub in r.groupby("model"):
                aa, bb = (
                    sub[sub.arm == v].set_index("rep").sort_index().J for v in (a, b)
                )
                d = aa - bb
                iv.append(
                    dict(
                        arm=a,
                        reference=b,
                        model=m,
                        metric="J",
                        gain=d.mean(),
                        lower=d.mean() - t.ppf(0.95, 11) * d.std(ddof=1) / np.sqrt(12),
                        gain_lower=np.nan,
                        tolerance=np.nan,
                    )
                )
            bounds.extend(dict(id=i, **v) for v in iv)
        ass = data["assignments"]
        control = ass[ass.arm == "control"].set_index("source_line")
        for arm in ["joint", "links_full"]:
            a = ass[ass.arm == arm].set_index("source_line")
            for label, valid in [
                ("ядро", a.core == True),
                ("вне ядра", a.core == False),
                ("перенос", a.group != a.start),
            ]:
                if not valid.any():
                    continue
                idx = a.index[valid]
                row = dict(id=i, arm=arm, stratum=label, n=len(idx))
                for col in ["margin", "J_H", "J_M"]:
                    row[col] = a.loc[idx, col].mean()
                    row["control_" + col] = control.loc[idx, col].mean()
                strata.append(row)
    tab = {k: pd.concat(rows, ignore_index=True) for k, rows in tables.items()}
    tab.update(
        summary=pd.DataFrame(summary),
        decisions=pd.DataFrame(gates),
        intervals=pd.DataFrame(bounds),
        strata=pd.DataFrame(strata),
    )
    g = tab["decisions"].query("arm=='joint' and reference=='control'")
    tab["features"] = pd.DataFrame(features)
    base = tab["summary"].query("arm=='control'").set_index("id")
    joint = tab["summary"].query("arm=='joint'").set_index("id")
    overview = joint[
        ["k", "mask", "core_groups", "core_rows", "moved", "reduced_frequency"]
    ].copy()
    overview.insert(
        0, "n", tab["assignments"].query("arm=='joint'").groupby("id").size()
    )
    for col in [
        "q",
        "c10",
        "sil",
        "unjustified",
        "worst",
        "hyper_ari",
        "multi_ari",
        "hyper_J",
        "multi_J",
        "hyper_weak",
        "multi_weak",
    ]:
        overview[col + "_12D"] = base[col]
        overview[col + "_joint"] = joint[col]
    tab["overview"] = overview.join(g.set_index("id")[["NI", "passes"]]).reset_index()
    policy = {}
    for election, part in [
        ("president", g[~g.id.isin(DUMA)]),
        ("duma", g[g.id.isin(DUMA)]),
    ]:
        assert len(part) == 5
        use = part.passes.sum() >= 3 and (part.mean_harm == "").all()
        policy[election] = dict(
            primary="stable_links" if use else "control",
            passed=int(part.passes.sum()),
            files_with_mean_harm=int(part.mean_harm.ne("").sum()),
            tested=len(part),
        )
    return tab, policy


def publish():
    tables, policy = calculate()
    dst = HERE / "tables"
    dst.mkdir(exist_ok=True)
    (HERE / "decision.json").write_text(
        json.dumps(policy, ensure_ascii=False, indent=2) + "\n"
    )
    titles = {
        "overview": "Итог по 10 массивам",
        "features": "Составы признаков",
        "summary": "Сравнение",
        "decisions": "Условия принятия",
        "strata": "Ядро и периферия",
        "intervals": "Парные границы",
        "native": "Исходные оценки",
        "outer": "Свежие повторы",
        "cores": "Ядра и опоры",
        "assignments": "Назначения",
        "groups": "Группы",
        "profiles": "Полные профили",
    }
    with pd.ExcelWriter(HERE / "Stable_links.xlsx", engine="xlsxwriter") as w:
        for key, title in titles.items():
            df = tables[key]
            df = df[["id", *[col for col in df if col != "id"]]]
            df.to_csv(dst / (key + ".csv"), index=False)
            df.to_excel(w, sheet_name=title, index=False)
            ws = w.sheets[title]
            ws.freeze_panes(1, 2)
            ws.autofilter(0, 0, len(df), len(df.columns) - 1)
            for j, col in enumerate(df):
                ws.set_column(
                    j,
                    j,
                    min(
                        52,
                        max(
                            12,
                            len(col) + 2,
                            int(df[col].astype(str).str.len().quantile(0.75)) + 2,
                        ),
                    ),
                )
    print(policy)


if __name__ == "__main__":
    publish()
