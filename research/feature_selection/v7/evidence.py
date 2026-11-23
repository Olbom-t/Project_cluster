"""Independent random realizations for the retrospective stage-7.1 evidence status."""

import json, sys, time
import numpy as np
import pandas as pd
from scipy.stats import t
from resolution import ROOT, MODELS, read_data, panels, write
from experiment import nested
from deliver import nested_stats


def run(tables, key):
    out = ROOT / "results" / key
    if not (out / "nested.done").exists():
        raise FileNotFoundError(f"Run the primary nested experiment for {key} first.")
    alt = ROOT / "development_7_1" / "results" / key
    alt.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((out / "lock.json").read_text())
    # Apply the exact original feature gate, including nested non-inferiority.
    a = pd.read_csv(out / "all_summary.csv").query('mode=="adaptive"').set_index("spec")
    h = (
        pd.read_csv(out / "hold_summary.csv")
        .query('mode=="adaptive"')
        .set_index("spec")
    )
    full, *_ = nested_stats(out, "full")
    eligible = []
    from resolution import old

    for s in a.index:
        if s != "full" and a.loc[s, "passed"] and h.loc[s, "passed"]:
            z, *_ = nested_stats(out, s)
            if z["outer_suitable"] and all(
                z["outer_" + m] >= full["outer_" + m] - 0.02 for m in MODELS
            ):
                eligible.append(
                    (
                        len(cfg["names"]) - len(old.removed(s)),
                        -min(h.loc[s, "hyper"], h.loc[s, "multi"]),
                        s,
                    )
                )
    s = min(eligible)[2] if eligible else "full"
    _, c, _, _ = read_data(tables, key)
    tr, _ = panels(len(c))
    nested(c, tr, cfg, s, alt, seed_offset=4000000)
    print(key, s, flush=True)


def classify():
    data = pd.read_csv(ROOT / "SUMMARY.csv", dtype={"id": str})
    result = []
    for r in data.itertuples():
        out = ROOT / "results" / r.id
        alt = ROOT / "development_7_1" / "results" / r.id
        a, da, ga, _ = nested_stats(out, r.spec)
        b, db, gb, _ = nested_stats(alt, r.spec)
        gr = pd.read_csv(out / "primary_groups.csv")
        pairable = set(gr.loc[gr.n >= 2, "cluster"])

        def supported(g):
            x = g.pivot(index="group", columns="model", values="Jlow")
            return set(x.index[x.min(axis=1) >= 0.5]) & pairable

        strong = supported(ga) & supported(gb)
        severe = []
        uncertain = []
        if r.compromise or not r.control_suitable or not b["outer_suitable"]:
            severe.append("не прошли структурные условия в одной из проверок")
        if not r.large_jack_confirmed:
            uncertain.append(
                "однородность крупнейшего типа не подтверждена удалением блоков"
            )
        if len(strong) < 2:
            uncertain.append(
                "менее двух воспроизводимых неединичных типов в обеих сериях"
            )
        z = dict(id=r.id, stage=r.stage, k=r.k, common_groups=len(strong))
        for m in MODELS:
            obs = pd.concat([da[da.model == m], db[db.model == m]])
            delta = obs.delta_retuning
            err = t.ppf(0.975, len(delta) - 1) * delta.sem()
            lo = delta.mean() - err
            hi = delta.mean() + err
            z.update(
                {
                    m + "_series1": a["outer_" + m],
                    m + "_series2": b["outer_" + m],
                    m + "_pooled": obs.ari.mean(),
                    m + "_delta": delta.mean(),
                    m + "_lower": lo,
                    m + "_upper": hi,
                    m + "_weak2": b["outer_peerweak_" + m],
                }
            )
            if hi < -0.02:
                severe.append("подтверждённая потеря ARI в " + m)
            elif lo < -0.02:
                uncertain.append("неухудшение ARI не подтверждено в " + m)
        z["status"] = (
            "компромисс"
            if severe
            else (
                "недостаточно свидетельств"
                if uncertain
                else "подтверждено в двух модельных сериях"
            )
        )
        z["reason"] = "; ".join(severe + uncertain) or "все условия пройдены"
        result.append(z)
    write(ROOT / "development_7_1", "STATUS", result)


if __name__ == "__main__":
    if sys.argv[1] == "summarize":
        classify()
    else:
        for key in sys.argv[2:]:
            run(sys.argv[1], key)
