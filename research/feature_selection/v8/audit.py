import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from method import ROOT, v, profile, panels, sampled_pairs

archive = ROOT.parent / "v7"
data = pd.read_csv(archive / "SUMMARY.csv", dtype={"id": str})


def run(tables):
    audit = []
    weight = []
    examples = []
    est = []
    for r in data.itertuples():
        out = archive / "results" / r.id
        group = pd.read_csv(out / "primary_groups.csv")
        g = group.dropna(subset=["q95"]).copy()
        n = g.n.to_numpy()
        w = n * (n - 1) / 2
        f, c, p, names = v.read_data(tables, r.id)
        lock = json.loads((out / "lock.json").read_text())
        names = lock["names"]
        weak = np.mean(pd.read_csv(out / "primary.csv").silhouette <= 0)
        for lim in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]:
            weight.append(
                dict(
                    key=r.id,
                    threshold=lim,
                    k=r.k,
                    singletons=len(group) - len(g),
                    pair_Q95=r.q95,
                    largest_share=r.largest,
                    largest_q95=r.large_q95,
                    worst_q95=g.q95.max(),
                    pair_mean_q95=np.average(g.q95, weights=w),
                    uik_mean_q95=np.average(g.q95, weights=n),
                    group_mean_q95=g.q95.mean(),
                    bad_UIK=g.loc[g.q95 > lim, "n"].sum() / r.n,
                    unassessable_UIK=(len(group) - len(g)) / r.n,
                    bad_groups=(g.q95 > lim).sum(),
                    large_pair_weight=w.max() / w.sum(),
                    sil=r.sil,
                    nonpositive_sil=weak,
                    median=r.median,
                    q90=r.q90,
                    own=r.own,
                    F5=r.F5,
                )
            )
        if r.id in ["05", "08"]:
            # Pick the closest pair in a deterministic sample, and report the actual distance.
            i, j = sampled_pairs(len(p))
            D = abs(p[i] - p[j]).sum(1) / 2
            for lim in [0.05, 0.1, 0.15, 0.2, 0.3, 0.4]:
                h = np.argmin(abs(D - lim))
                a, b = i[h], j[h]
                for ix, u in enumerate([a, b]):
                    examples.append(
                        dict(
                            key=r.id,
                            target=lim,
                            actual=D[h],
                            member=ix + 1,
                            uik=f.uik.iloc[u],
                            valid=int(c[u].sum()),
                            source_line=f.source_line.iloc[u],
                            names=json.dumps(names, ensure_ascii=False),
                            votes=json.dumps(c[u].tolist()),
                            shares=json.dumps(p[u].tolist()),
                        )
                    )
        for phase, file, ix in [
            ("control", "hold_summary", panels(len(c), "B")[1]),
            ("whole", "all_summary", np.arange(len(c))),
        ]:
            a = pd.read_csv(out / (file + ".csv")).query('mode=="adaptive"')
            b = a[a.spec == "full"].iloc[0]
            _, q, j0, _ = profile(c[ix], "full", (b.algorithm, int(b.k)))
            for z in a[a.spec != "full"].itertuples():
                _, tq, j1, _ = profile(c[ix], z.spec, (z.algorithm, z.k))
                delta = np.array([z.q95 - b.q95, z.own - b.own, b.sil - z.sil])
                err = t.ppf(0.99, 7) * np.sqrt(7) * (j1 - j0).std(axis=0)
                budget = np.array(
                    [v.eps(b.q95), min(0.005, 0.05 * max(b.own, 0.02)), 0.02]
                )
                for scale in [0.5, 1, 2]:
                    lower = delta - err
                    upper = delta + err
                    gain = z.gain
                    precision = min(z.lo_hyper, z.lo_multi) >= -0.02 * scale
                    geometry = (
                        all(upper <= budget * scale + 1e-12)
                        and z.loss99 <= 0.02 * scale + 1e-12
                    )
                    structural = (
                        z.suitable and lock["specs"][z.spec]["training_violations"] == 0
                    )
                    effective = z.spec.startswith("pool")
                    est.append(
                        dict(
                            key=r.id,
                            phase=phase,
                            spec=z.spec,
                            scale=scale,
                            minimal=precision and geometry and structural and effective,
                            conservative=precision
                            and geometry
                            and structural
                            and effective
                            and gain,
                        )
                    )
                audit.append(
                    dict(
                        key=r.id,
                        phase=phase,
                        spec=z.spec,
                        old_pass=z.passed,
                        old_gain=z.gain,
                        delta_H=z.delta_hyper,
                        lo_H=z.lo_hyper,
                        hi_H=z.hi_hyper,
                        delta_M=z.delta_multi,
                        lo_M=z.lo_multi,
                        hi_M=z.hi_multi,
                        geometric_breach=(not z.geometry or z.loss99 > 0.02),
                        loss99=z.loss99,
                        proven_quality_deterioration=bool(np.any(delta - err > budget)),
                        geometric_NI_uncertain=bool(
                            np.any((delta - err <= budget) & (delta + err > budget))
                        ),
                        proven_stability_deterioration=min(z.hi_hyper, z.hi_multi)
                        < -0.02,
                        uncertain_stability_NI=any(
                            lo < -0.02 <= hi
                            for lo, hi in [
                                (z.lo_hyper, z.hi_hyper),
                                (z.lo_multi, z.hi_multi),
                            ]
                        ),
                        no_confirmed_gain=not z.gain,
                        structural_failure=not structural,
                        delta_q95=delta[0],
                        lower_q95=(delta - err)[0],
                        upper_q95=(delta + err)[0],
                        q95_budget=budget[0],
                    )
                )
    for name, rows in [
        ("audited_reductions", audit),
        ("weights", weight),
        ("calibration_pairs", examples),
        ("archive_sensitivity", est),
    ]:
        pd.DataFrame(rows).to_csv(ROOT / "results" / (name + ".csv"), index=False)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
