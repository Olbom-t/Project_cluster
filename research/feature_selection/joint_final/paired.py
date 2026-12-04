"""Matched factorial arms and unchanged CM1.2-D admission on the locked bank."""

from pathlib import Path
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
AREA = HERE.parent
sys.path.insert(0, str(AREA / "full_profile_final"))
from compare_full import (
    geometry,
    fields,
    old,
    margins,
    assignments,
    load,
    real_dir,
    chance,
    ancestry,
)
from median_partition import anchored_partition
from outcomes import shape_checks
from expand import bank, screen, witness
from publish_decisions import external_verdict

OUT = HERE / "results"
BANK = pd.read_csv(HERE / "bank.csv")
PRIOR = AREA / "full_profile_final/anchored"


def reduced_fit(c, s, cfg, anchored):
    W = old.exact_matrix(c, s)
    z = old.fit(W, cfg)[0]
    if not anchored:
        return z
    view = old.counts(c, s) / c.sum(axis=1, keepdims=True)
    u, _, ok = anchored_partition(view, W, z, margins(W, z))
    if not ok:
        raise ArithmeticError("Median fit did not converge")
    return u


def paired_NI(c, cfg, y, labels, mult):
    active = set(labels)
    history = {a: [[], []] for a in active}
    evidence = {}
    prev = 0
    for R in [12, 32, 96]:
        if not active:
            break
        for h, model in enumerate(["hyper", "multi"]):
            for j in range(prev, R):
                x = old.draw(c, 6321800 + 100000 * h + j, model)
                yy = old.fit(old.exact_matrix(x, old.atom(x.shape[1])), cfg)[0]
                ar, peer, _ = old.overlap(y, yy)
                for key in active:
                    s, arm = key
                    zz = reduced_fit(x, s, cfg, arm == "Г")
                    az, p, _ = old.overlap(labels[key], zz)
                    history[key][h].append(
                        [az, np.nan_to_num(p).mean(), ar, np.nan_to_num(peer).mean()]
                    )
        for key in list(active):
            values = np.array(history[key])
            status, lo, hi, _ = old.status(values[:, :, :2] - values[:, :, 2:], mult, R)
            h, m = values[:, :, 0].mean(axis=1)
            evidence[key] = dict(
                inner=status,
                R=R,
                NI_H=h,
                NI_M=m,
                NI_lower=lo.min(),
                accepted=status == "NI" and h >= 0.5 and m > 0,
            )
            if status != "uncertain":
                active.remove(key)
        prev = R
    return evidence


def scope(i, model, j, raw, order, names):
    root = real_dir(i)
    if model == "native":
        r = pd.read_csv(root / f"decisions/{i:02}.csv").query("mode=='default'").iloc[0]
        return raw, (r.alg, int(r.k)), None
    sample = old.draw(raw, 8121000 + i * 1000 + j + 100000 * (model == "multi"), model)
    c, perm = old.canonical(sample, [names[h] for h in order])
    r = (
        pd.read_csv(root / f"outer/{i:02}_{model}_{j:02}.csv")
        .query("mode=='joint'")
        .iloc[0]
    )
    return c, (r.alg, int(r.k)), ([order[h] for h in perm], r)


def rowbase(arm, metric, base, **extra):
    return dict(
        arm=arm,
        **fields(metric),
        gain_Q=base["q"] - metric["q"],
        gain_C=metric["c10"] - base["c10"],
        **extra,
    )


def run(i):
    start = time.monotonic()
    f, x, names, _, _ = load(i)
    initial, order = old.canonical(x, names)
    masks = BANK[BANK.id == i]
    bnative = pd.read_csv(PRIOR / f"native_{i}.csv").iloc[0]
    brep = pd.read_csv(PRIOR / f"repeat_{i}.csv").set_index(["model", "rep"])
    blabel = pd.read_csv(PRIOR / f"labels_{i}.csv")
    assert list(f.source_line) == list(blabel.source_line)
    rows = []
    selections = []
    native_labels = {}
    reference = {}
    dest = OUT / str(i)
    dest.mkdir(exist_ok=True, parents=True)
    for model, j in [("native", 0)] + [
        (m, j) for m in ["hyper", "multi"] for j in range(16)
    ]:
        nat = model == "native"
        c, cfg, info = scope(i, model, j, initial, order, names)
        F = old.exact_matrix(c, old.atom(c.shape[1]))
        local_order = order if nat else info[0]
        y = blabel.full.to_numpy() - 1 if nat else old.fit(F, cfg)[0]
        g = geometry(F, y)
        core = margins(F, y)
        mult = (
            len(pd.read_csv(AREA / f"cm1_expanded/results/{i}/coverage.csv"))
            if nat
            else len(bank(c, screen(c, y)[0]))
        )
        cached = bnative if nat else brep.loc[model, j]
        numeric = {k: cached[k] for k in fields(g)}
        a = rowbase(
            "А",
            g,
            g,
            mask="FULL",
            dim=13,
            unrepaired=0,
            margin_nonpositive=(core <= 0).mean(),
        )
        b = rowbase("Б", numeric, g, mask="FULL", dim=13)
        if nat:
            native_labels["А", "FULL"] = y
            native_labels["Б", "FULL"] = blabel.candidate.to_numpy() - 1
            b.update(
                unrepaired=cached.unrepaired,
                margin_nonpositive=cached.margin_nonpositive,
            )
            np.testing.assert_allclose(
                [g[k] for k in fields(g)],
                [cached["base_" + k] for k in fields(g)],
                atol=1e-10,
            )
        else:
            r = info[1]
            np.testing.assert_allclose(
                [r.ari, g["q"], g["c10"]],
                [
                    old.overlap(native_labels["А", "FULL"], y)[0],
                    cached.base_q,
                    cached.base_c10,
                ],
                atol=1e-10,
            )
            a.update(ari=r.ari, J=r.peer, weak=r.weak)
            b.update(ari=cached.ari, J=cached.J, weak=cached.weak)
        current = [a, b]
        passes = {}
        labs = {}
        for maskrow in masks.itertuples():
            mask = maskrow.mask
            s = old.backmap(old.spec(mask), local_order)
            W = old.exact_matrix(c, s)
            view = old.counts(c, s) / c.sum(axis=1, keepdims=True)
            z = old.fit(W, cfg)[0]
            mW = margins(W, z)
            u, it, ok = anchored_partition(view, W, z, mW)
            assert ok and np.array_equal(u[mW > 0.02 + 1e-12], z[mW > 0.02 + 1e-12])
            left, right = witness(F, W, y, core > 0.02 + 1e-12)
            for arm, lab in [("В", z), ("Г", u)]:
                assert len(lab) == len(y) and len(np.unique(lab)) == cfg[1]
                gm = geometry(F, lab)
                upper = (
                    gm["q"]
                    - g["q"]
                    + t.ppf(1 - 0.05 / mult, 7)
                    * np.sqrt(7)
                    * np.std(gm["jq"] - g["jq"])
                )
                checks = shape_checks(pd.Series(gm), pd.Series(g), upper)
                bad, repaired = assignments(F, W, y, lab, core)
                checks.update(individual=bad == len(repaired), pair=left < 0)
                failures = ",".join(k for k, v in checks.items() if not v)
                entry = rowbase(
                    arm,
                    gm,
                    g,
                    mask=mask,
                    point=maskrow.point,
                    dim=maskrow.dim,
                    failures=failures,
                    unrepaired=bad - len(repaired),
                    individual_flags=bad,
                    protected_pair_veto=left >= 0,
                    upper=upper,
                    residue=ancestry(y, lab, g, gm),
                    qpath=g["q"] - gm["q"] >= 0.01 - 1e-12 and upper < 0,
                    cpath=gm["c10"] - g["c10"] >= 0.05 - 1e-12
                    and gm["q"] - g["q"] <= 0.01 + 1e-12,
                    inner="не требуется" if failures else "pending",
                    accepted=False,
                )
                if nat:
                    native_labels[arm, mask] = lab
                    entry["margin_nonpositive"] = (margins(F, lab) <= 0).mean()
                    entry["max_TV_loss"] = max(
                        np.max(F[t] - W[t]) for t in range(len(y))
                    )
                else:
                    ari, peer, _ = chance(native_labels[arm, mask], lab, 91000 + j)
                    entry.update(ari=ari, J=peer.mean(), weak=(peer < 0.5).mean())
                current.append(entry)
                labs[arm, mask] = lab
                if not failures:
                    passes[s, arm] = lab
        ni = paired_NI(c, cfg, y, passes, mult)
        for e in current:
            e.update(
                id=i, n=len(y), model=model, rep=j, alg=cfg[0], k=cfg[1], mult=mult
            )
            if e["arm"] in ("В", "Г"):
                k = (old.backmap(old.spec(e["mask"]), local_order), e["arm"])
                if k in ni:
                    e.update(ni[k])
        rows.extend(current)
        for arm in ["В", "Г"]:
            valid = [r for r in current if r["arm"] == arm and r.get("accepted")]
            w = (
                min(
                    valid,
                    key=lambda v: (
                        v["dim"],
                        v["q"],
                        old.backmap(old.spec(v["mask"]), local_order),
                    ),
                )
                if valid
                else a
            )
            output = labs[arm, w["mask"]] if valid else y
            rec = dict(
                id=i,
                model=model,
                rep=j,
                arm=arm,
                mask=w["mask"],
                dim=w["dim"],
                reduced=bool(valid),
                qpath=w.get("qpath", False),
                cpath=w.get("cpath", False),
                q=w["q"],
                c10=w["c10"],
                gain_Q=w["gain_Q"],
                gain_C=w["gain_C"],
            )
            if nat:
                reference[arm] = output
            else:
                ar, p, _ = chance(reference[arm], output, 91000 + j)
                rec.update(
                    ARI=ar,
                    delta_ARI=ar - a["ari"],
                    delta_J=p.mean() - a["J"],
                    weak=(p < 0.5).mean(),
                )
                for h in ["q", "c10", "sil", "bigq", "worst"]:
                    diff = w[h] - g[h]
                    rec["slack_" + h] = (
                        diff + 0.02 if h in ["c10", "sil"] else old.v.eps(g[h]) - diff
                    )
            selections.append(rec)
        if nat:
            f = f[["source_line", "uik"]].copy()
            for (arm, mask), lab in native_labels.items():
                f[arm + " " + mask] = lab + 1
            f.to_csv(dest / "labels.csv", index=False)
            pd.DataFrame(current).to_csv(dest / "native.csv", index=False)
    sel = pd.DataFrame(selections)
    sel.to_csv(dest / "selections.csv", index=False)
    pd.DataFrame(rows).to_csv(dest / "evaluations.csv", index=False)
    decisions = []
    for arm, a in sel.groupby("arm"):
        w = a[a.model == "native"].iloc[0]
        repeats = a[a.model != "native"]
        decisions.append(
            dict(
                id=i,
                arm=arm,
                decision=external_verdict(w, repeats),
                mask=w["mask"],
                reductions_H=int(repeats.query("model=='hyper'").reduced.sum()),
                reductions_M=int(repeats.query("model=='multi'").reduced.sum()),
                seconds=time.monotonic() - start,
            )
        )
    pd.DataFrame(decisions).to_csv(dest / "decisions.csv", index=False)
    print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, [int(i) for i in sys.argv[1:]] or [5, 7, 17]))
