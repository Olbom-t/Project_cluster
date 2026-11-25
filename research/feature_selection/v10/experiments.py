import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.stats import t
from select10 import Trial, compact, rowkey, select_grid, children
from search10 import (
    ROOT,
    SETTINGS,
    WIDE,
    atom,
    coords,
    fit,
    dist,
    name,
    overlap,
    panel,
    project,
    search,
    stage_a,
    v,
    historical,
)
from metrics10 import KS, geometry, ordered, projected_loss
from pilot import tables
from generators import sample
from selection9 import run as old_run

OUT = ROOT / "results"
OLD = ROOT.parent / "v9"
SCENARIOS = {1: 9, 2: 10, 3: 13, 4: 11, 5: 12, 6: 8, 7: 5}


def synth(sc, rep):
    return sample(SCENARIOS[sc], 810000 + 1000 * sc + rep)


def save(rows, folder, kind):
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(folder / (kind + ".csv"), index=False)


def data(key):
    f, c, _, names = v.read_data(tables, key)
    return f, c, names


def spec(s):
    return tuple(map(int, str(s).split(".")))


def record(r, d):
    return dict(spec=name(r["s"]), dim=coords(r["s"], d), alg=r["alg"], k=r["k"])


def fixed_diag(c, keys, seed=3413301, reps=24):
    p = stage_a.shares(c)
    z = {k: fit(dist(project(p, k[0])), k[1:])[0] for k in keys}
    out = {k: {} for k in keys}
    for j, m in enumerate(v.MODELS):
        arrays = {k: [] for k in keys}
        pj = {k: [] for k in keys}
        gj = {k: [] for k in keys}
        for i in range(reps):
            x = stage_a.shares(stage_a.draw(c, seed + j * 90000 + i, m))
            for k in keys:
                y = fit(dist(project(x, k[0])), k[1:])[0]
                ar, pe, gr = overlap(z[k], y)
                arrays[k].append(ar)
                pj[k].append(np.nan_to_num(pe))
                gj[k].append(gr)
        for k in keys:
            h = "HM"[j]
            out[k][h] = np.mean(arrays[k])
            out[k]["se_" + h] = np.std(arrays[k], ddof=1) / np.sqrt(reps)
            out[k]["weak_" + h] = np.mean(np.mean(pj[k], 0) < 0.5)
            out[k]["group_" + h] = np.mean(gj[k], 0)
    return out


def real(key):
    folder = OUT / "real" / key
    f, c, names = data(key)
    begin = perf_counter()
    trial = Trial(c)
    base, win, curves, gates = trial.run()
    wins = dict(win)
    wins["full", "baseline"] = base
    # On the same enlarged candidate bank rerun parameter ranking on the old grid.
    # Compare full fits and per-dimension panel winners under each grid.
    short = select_grid(trial.grid[trial.bits], KS[:4])
    wins["short", "baseline"] = short
    rows = []
    for grid, ks in (("old", KS[:4]), ("expanded", KS)):
        b = select_grid(trial.grid[trial.bits], ks)
        for mode in ("adaptive", "fixed"):
            choices = [
                select_grid(trial.grid[s], ks)
                if mode == "adaptive"
                else next(
                    r for r in trial.grid[s] if (r["alg"], r["k"]) == (b["alg"], b["k"])
                )
                for s in sorted(trial.candidates)
            ]
            _, curve = trial.finalists(choices, b)
            rows.extend(dict(grid=grid, mode=mode, **r) for r in curve)
    save(rows, folder, "curves")
    # Each grid row has verified whole-file coverage at all four targets.
    grid_whole = []
    for r in trial.grid[trial.bits]:
        g = trial.full(r)
        grid_whole.append(
            dict(
                **record(r, trial.d),
                **{a: b for a, b in compact(g).items() if a not in ("alg", "k")},
                panel_c10=r["c10"],
                panel_H=r["H"],
                panel_M=r["M"],
                panel_Q95=r["q"],
            )
        )
    save(grid_whole, folder, "base_grid")
    old = pd.read_csv(OLD / "SUMMARY.csv", dtype={"key": str}).set_index("key").loc[key]
    wins["v9", "original"] = dict(s=spec(old.s), alg=old.alg, k=int(old.k))
    keys = set(rowkey(r) for r in wins.values())
    diag = fixed_diag(c, keys)
    rows = []
    groups = []
    labels = f[["uik", "source_line"]].copy()
    for (mode, direction), r in wins.items():
        k = rowkey(r)
        g = trial.full(r)
        ds = diag[k]
        loss = trial.exactloss.get(k[0])
        if loss is None:
            loss = projected_loss(*trial.wo[:3], project(trial.p, k[0]))
        row = dict(
            mode=mode,
            direction=direction,
            n=len(c),
            d=c.shape[1],
            **record(r, trial.d),
            cols=len(k[0]),
            rank=np.linalg.matrix_rank(
                project(trial.p, k[0]) - project(trial.p, k[0]).mean(0)
            ),
        )
        row.update(compact(g))
        row.update({a: b for a, b in ds.items() if not a.startswith("group_")})
        row.update(
            loss=loss,
            seconds=perf_counter() - begin,
            broad=trial.broad,
            stage2=len(trial.candidates),
        )
        rows.append(row)
        labels[mode + "_" + direction] = g["y"] + 1
        for i, (n, q, u) in enumerate(g["groups"]):
            groups.append(
                dict(
                    mode=mode,
                    direction=direction,
                    group=i + 1,
                    n=int(n),
                    q=q,
                    upper=u,
                    H=ds["group_H"][i],
                    M=ds["group_M"][i],
                )
            )
    save(rows, folder, "summary")
    save(groups, folder, "groups")
    save(gates, folder, "gates")
    save(labels, folder, "labels")
    save(
        [dict(mode=m, direction=d, spec=s, children=n) for m, d, s, n in trial.local],
        folder,
        "local",
    )
    (folder / "features.json").write_text(json.dumps(names, ensure_ascii=False))
    print("real", key, round(perf_counter() - begin, 1), flush=True)


def eq(c, ref, other, tr):
    a, b = tr.full(ref), tr.full(other)
    delta = abs(a["q"] - b["q"]) + t.ppf(0.95, 7) * np.sqrt(7) * np.std(
        a["jq"] - b["jq"]
    )
    cov = abs(a["c10"] - b["c10"])
    dif = tr.stability(ref) - tr.stability(other)
    bound = abs(dif.mean(1)) + t.ppf(0.95, 11) * dif.std(1, ddof=1) / np.sqrt(12)
    yes = bool(
        delta <= min(v.eps(a["q"]), v.eps(b["q"])) + 1e-12
        and cov <= 0.02 + 1e-12
        and np.max(bound) <= 0.02 + 1e-12
    )
    if ref["s"] == other["s"]:
        loss = 0.0
    else:
        i, j = tr.wo[1:3]
        x, z = project(tr.p, ref["s"]), project(tr.p, other["s"])
        diff = []
        for l in range(0, len(i), 50000):
            u, w = i[l : l + 50000], j[l : l + 50000]
            diff.extend([0.5 * abs(abs(x[u] - x[w]).sum(1) - abs(z[u] - z[w]).sum(1))])
        loss = np.quantile(np.concatenate(diff), 0.99)
    return dict(
        equivalent_quality=yes,
        equivalent_repr=yes and loss <= 0.02 + 1e-12,
        common_ARI=overlap(a["y"], b["y"])[0],
        distance_difference=loss,
        upper_abs_Q=delta,
        abs_C10=cov,
        upper_stability=np.max(bound),
    )


def outer(key, h):
    _, c, _ = data(key)
    orig = Trial(c)
    base, w, _, _ = orig.run()
    chosen = w["adaptive", "cluster"]
    z = orig.full(chosen)
    b = orig.full(base)
    prev = pd.read_csv(OLD / "results" / "closure.csv", dtype={"key": str, "s": str})
    prev = prev[(prev.key == key) & prev.cluster_pass]
    pinned = [dict(s=spec(r.s), alg=r.algorithm, k=r.k) for r in prev.itertuples()]
    oldbase = dict(
        s=orig.bits, alg=prev.iloc[0].base_algorithm, k=int(prev.iloc[0].base_k)
    )
    cache = {}
    folder = OUT / "outer" / (key + "_" + str(h))
    for i in range(32):
        if (folder / (str(i) + ".csv")).exists():
            continue
        tic = perf_counter()
        cnew = stage_a.draw(c, 310092101 + int(key) * 10000 + h * 1000 + i, v.MODELS[h])
        tr = Trial(cnew)
        br, sw, _, _ = tr.run()
        r = sw["adaptive", "cluster"]
        g = tr.full(r)
        gb = tr.full(br)
        samegeom = geometry(orig.wo, g["y"], r["k"], True)
        rows = []
        for tag, ref, now in [("new", chosen, r)] + [("old", x, r) for x in pinned]:
            refg = orig.full(ref)
            pair = (rowkey(ref), rowkey(now))
            if pair not in cache:
                cache[pair] = eq(c, ref, now, orig)
            pr = tr.full(ref)
            oldb = tr.full(oldbase)
            rows.append(
                dict(
                    target=tag,
                    reference=name(ref["s"]),
                    reference_alg=ref["alg"],
                    reference_k=ref["k"],
                    **record(r, orig.d),
                    seed=310092101 + int(key) * 10000 + h * 1000 + i,
                    same_set=r["s"] == ref["s"],
                    same_config=rowkey(r) == rowkey(ref),
                    reduced=coords(r["s"], orig.d) < orig.d - 1,
                    same_dim=coords(r["s"], orig.d) == coords(ref["s"], orig.d),
                    ari_pipeline=overlap(refg["y"], g["y"])[0],
                    ari_full=overlap(b["y"], gb["y"])[0],
                    base_alg=br["alg"],
                    base_k=br["k"],
                    base_Q=gb["q"],
                    base_C10=gb["c10"],
                    fixed_target_ari=overlap(refg["y"], pr["y"])[0],
                    fixed_oldbase_ari=overlap(orig.full(oldbase)["y"], oldb["y"])[0],
                    fixed_target_Q=pr["q"],
                    fixed_target_C10=pr["c10"],
                    fixed_oldbase_Q=oldb["q"],
                    fixed_oldbase_C10=oldb["c10"],
                    ref_Q=refg["q"],
                    ref_C10=refg["c10"],
                    Q=g["q"],
                    C10=g["c10"],
                    common_profiles_Q=samegeom["q"],
                    common_profiles_C10=samegeom["c10"],
                    quality_repeated=abs(samegeom["q"] - refg["q"])
                    <= v.eps(refg["q"]) + 1e-12
                    and abs(samegeom["c10"] - refg["c10"]) <= 0.02 + 1e-12,
                    **cache[pair],
                    seconds=perf_counter() - tic,
                )
            )
        save(rows, folder, str(i))
    print("outer", key, h, flush=True)


def syn(sc, i):
    folder = OUT / "synthetic"
    tic = perf_counter()
    c, y, targets = synth(sc, i)
    tr = Trial(c)
    base, w, _, gate_log = tr.run()
    newtime = perf_counter() - tic
    tic = perf_counter()
    prior = old_run(c, export_curve=False)
    oldtime = perf_counter() - tic
    candidates = [(m + "_" + d, r, newtime) for (m, d), r in w.items()]
    candidates.append(("full", base, newtime))
    for dr in ("geometry", "cluster"):
        r = (
            prior["decisions"]
            .query("mode=='adaptive' and direction==@dr and strict==False")
            .iloc[0]
        )
        candidates.append(
            ("v9_" + dr, {"s": r.s, "alg": r.alg, "k": int(r.k)}, oldtime)
        )
    rows = []
    truth = {sum(1 << j for j in block) for block in targets}
    audit_rows = []
    for (mode, dr), winner in w.items():
        subset = [rr for rr in gate_log if rr["mode"] == mode]
        initial = [rr["dim"] for rr in subset if not rr["local"] and rr[dr]]
        audit_rows.append(
            dict(
                mode=mode,
                direction=dr,
                initial_dim=min(initial, default=tr.d - 1),
                final_dim=coords(winner["s"], tr.d),
                local_tests=sum(rr["local"] for rr in subset),
                local_steps=sum(a == mode and b == dr for a, b, _, _ in tr.local),
            )
        )
    save(audit_rows, OUT / "synthetic_local", f"{sc}_{i}")
    if truth:
        known = tuple(
            sorted([b for b in tr.bits if not any(b & m for m in truth)] + list(truth))
        )
        num = len({rr["spec"] for rr in gate_log if not rr["local"]})
        budget = max(1, 2 * tr.d * (num + tr.d * (tr.d - 1) // 2))
        knownrows = []
        for mode in ("adaptive", "fixed"):
            gg = tr.stage(known)
            r = (
                select_grid(gg)
                if mode == "adaptive"
                else next(
                    z for z in gg if (z["alg"], z["k"]) == (base["alg"], base["k"])
                )
            )
            cl, ge, gain = tr.certify(r, base, budget)
            gg = tr.full(r)
            knownrows.append(
                dict(
                    mode=mode,
                    **record(r, tr.d),
                    nominated=any(
                        row["mode"] == mode and row["spec"] == name(known)
                        for row in gate_log
                    ),
                    cluster_pass=cl,
                    geometry_pass=ge,
                    stability_gain=gain,
                    truth_ari=overlap(y, gg["y"])[0],
                    **{a: b for a, b in compact(gg).items() if a not in ("alg", "k")},
                )
            )
        save(knownrows, OUT / "synthetic_known", f"{sc}_{i}")
    for kind, r, seconds in candidates:
        g = tr.full(r)
        s = r["s"]
        derived = {b for b in s if b.bit_count() > 1}
        # Recovery of a full block must preserve other coordinates, separately
        # discriminate physical distortion from a wrong feature operation.
        preserved = all(b in s for b in tr.bits if not any(b & m for m in truth))
        exact = bool(truth == derived and sum(s) == sum(tr.bits))
        rows.append(
            dict(
                sc=sc,
                rep=i,
                kind=kind,
                **record(r, tr.d),
                d=tr.d,
                seconds=seconds,
                truth_blocks=".".join(map(str, sorted(truth))),
                exact=exact if truth else np.nan,
                found_fraction=len(truth & derived) / len(truth) if truth else np.nan,
                wrong_operation=bool(not preserved or derived - truth)
                if sc != 7
                else np.nan,
                reduced=coords(s, tr.d) < tr.d - 1,
                latent=overlap(y, g["y"])[0] if y is not None else np.nan,
                q=g["q"],
                c10=g["c10"],
                loss=projected_loss(*tr.wo[:3], project(tr.p, s)),
                structure_defined=y is not None,
            )
        )
    if sc == 6:
        oracle = tuple(
            sorted([b for b in tr.bits if not any(b & m for m in truth)] + list(truth))
        )
        rr = dict(s=oracle, alg="medoids", k=3)
        for kind, comp in (
            ("known_noise_pool", rr),
            ("matched_full", dict(s=tr.bits, alg="medoids", k=3)),
        ):
            g = tr.full(comp)
            rows.append(
                dict(
                    sc=sc,
                    rep=i,
                    kind=kind,
                    **record(comp, tr.d),
                    d=tr.d,
                    q=g["q"],
                    c10=g["c10"],
                    latent=overlap(y, g["y"])[0],
                )
            )
    save(rows, folder, f"{sc}_{i}")
    print("synth", sc, i, flush=True)


if __name__ == "__main__":
    import sys

    mode, *args = sys.argv[1:]
    if mode == "real":
        for k in args:
            real(k)
    elif mode == "outer":
        for a in args:
            k, h = a.split("_")
            outer(k, int(h))
    elif mode == "syn":
        for a in args:
            sc, i = map(int, a.split("_"))
            syn(sc, i)
