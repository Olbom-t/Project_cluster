"""Selection, fixed-resolution controls, perturbation and nested retuning."""

import argparse, json, time
import numpy as np
import pandas as pd
from resolution import (
    ROOT,
    P,
    MODELS,
    MODES,
    stage_a,
    old,
    read_data,
    panels,
    project,
    dist,
    seed,
    fit,
    overlap,
    search,
    eps,
    lower,
    peerweak,
    write,
)


def screen(c, ident):
    p = stage_a.shares(c)
    F = dist(p)
    n, d = p.shape
    partners = [stage_a.which_pair(c, j) for j in range(d)]
    specs = ["full"] + ["drop_" + str(j + 1) for j in range(d)]
    specs += sorted({old.maskid("pool", [j, l]) for j, l in enumerate(partners)})
    draws = {s: {m: [] for m in MODELS} for s in specs}
    base = {}
    rows = []
    for s in specs:
        D = dist(p, s)
        y, md = fit(D, ident)
        base[s] = y
        q, *_ = old.quality(F, y, md)
        rows.append(dict(spec=s, **q, **old.pairloss(D, F)))
    for model in MODELS:
        for rep in range(P["screen_repeats"]):
            q = stage_a.shares(
                stage_a.draw(c, seed(P["seeds"]["screen"], model, rep), model)
            )
            for s in specs:
                z, _ = fit(dist(q, s), ident)
                draws[s][model].append(overlap(base[s], z)[0])
    ref = rows[0]
    for row in rows:
        s = row["spec"]
        for m in MODELS:
            row["delta_" + m] = np.mean(draws[s][m]) - np.mean(draws["full"][m])
        row["min_gain"] = min(row["delta_" + m] for m in MODELS)
        row["geometry"] = geometry(row, ref)
    z = pd.DataFrame(rows)
    selected = []
    for prefix in ["drop", "pool"]:
        group = z[z.spec.str.startswith(prefix)]
        selected.append(
            group.sort_values(
                ["geometry", "min_gain", "loss99", "spec"],
                ascending=[False, False, True, True],
            )
            .iloc[0]
            .spec
        )
    return selected, z, partners


def geometry(x, b):
    return bool(
        x["own"] <= b["own"] + min(0.005, 0.05 * max(b["own"], 0.02)) + 1e-12
        and x["q95"] <= b["q95"] + eps(b["q95"])
        and x["sil"] >= b["sil"] - 0.02
    )


def prepare(tables, key):
    out = ROOT / "results" / key
    out.mkdir(exist_ok=True, parents=True)
    _, c, _, names = read_data(tables, key)
    tr, te = panels(len(c))
    cfg = {}
    grids = []

    def tune(s):
        wins, g, h = search(c[tr], s, P["seeds"]["selection"], True)
        best = wins["balanced"]
        row = g[(g.algorithm == best[0]) & (g.k == best[1])].iloc[0]
        cfg[s] = dict(modes=wins, halves=h, training_violations=int(row.violations))
        grids.append(g.assign(spec=s))
        return best

    best = tune("full")
    chosen, z, partners = screen(c[tr], best)
    for s in chosen:
        tune(s)
    write(out, "grid", pd.concat(grids))
    write(out, "screen", z)
    config = dict(
        specs=cfg,
        partners=partners,
        n=len(c),
        d=len(names),
        names=names,
        panel_size=len(tr),
    )
    (out / "lock.json").write_text(json.dumps(config, ensure_ascii=False, indent=2))
    return config


def fixed(c, ids, config, out, phase, legacy=None):
    p = stage_a.shares(c)
    F = dist(p)
    n = len(p)
    ii = np.triu_indices(n, 1)
    T = np.quantile(F[ii], 0.95)
    del ii
    configs = config["specs"]
    full = tuple(configs["full"]["modes"]["balanced"])
    jobs = {}
    for s, entry in configs.items():
        jobs["fixed", s] = (s, full)
        jobs["adaptive", s] = (s, tuple(entry["modes"]["balanced"]))
    if legacy:
        jobs["v5", "full"] = ("full", ("v5_" + legacy[0], legacy[1]))
    base = {}
    metrics = {}
    rr = []
    gr = []
    points = {}
    for s, ident in set(jobs.values()):
        D = F if s == "full" else dist(p, s)
        y, md = (
            old.fit(D, ident[1], ident[0][3:])
            if ident[0].startswith("v5_")
            else fit(D, ident)
        )
        q, grp, own, margin, sil = old.quality(F, y, md)
        largest = max(grp, key=lambda v: v["n"])
        q.update(
            large_n=largest["n"],
            large_q95=largest["q95"],
            large_q90=largest["q90"],
            large_F5=largest["F5"],
            large_group=largest["cluster"],
            global_q95=T,
            min_n=min(g["n"] for g in grp),
            median_n=float(np.median([g["n"] for g in grp])),
        )
        q.update(
            old.pairloss(D, F)
            if s != "full"
            else dict(loss=0.0, loss99=0.0, lossmax=0.0, false_close=0.0)
        )
        metrics[s, ident] = q
        base[s, ident] = (y, md, grp)
        if phase == "all":
            points[s, ident] = pd.DataFrame(
                dict(uik=ids, group=y, own=own, gap=margin, silhouette=sil)
            )
    del D
    for h, m in enumerate(MODELS):
        buf = {k: [] for k in base}
        for rep in range(P["fixed_repeats"]):
            q = stage_a.shares(
                stage_a.draw(
                    c,
                    seed(P["seeds"]["control" if phase == "hold" else "whole"], m, rep),
                    m,
                )
            )
            for s in set(v[0] for v in base):
                D = dist(q, s)
                for pair, (y, _, _) in base.items():
                    if pair[0] != s:
                        continue
                    ident = pair[1]
                    start = time.perf_counter()
                    isolated_v5 = ident[0].startswith("v5_")
                    z, _ = (
                        old.fit(D, ident[1], ident[0][3:])
                        if isolated_v5
                        else fit(D, ident)
                    )
                    ari, pj, gj = overlap(y, z)
                    ok, _ = old.align(y, z)
                    buf[pair].append((ari, pj, gj, ok))
                    rr.append(
                        dict(
                            spec=s,
                            algorithm=ident[0],
                            k=ident[1],
                            model=m,
                            rep=rep,
                            ari=ari,
                            seconds=time.perf_counter() - start,
                        )
                    )
        for pair, records in buf.items():
            s, ident = pair
            y, md, grp = base[pair]
            data = metrics[pair]
            ari, pj, gj, matched = map(np.stack, zip(*records))
            J = gj.mean(0)
            conf = matched.mean(0)
            peers = stage_a.peer_average(pj)
            data.update(
                {
                    m: ari.mean(),
                    "sd_" + m: ari.std(ddof=1),
                    "q10_" + m: np.quantile(ari, 0.1),
                    "q90_" + m: np.quantile(ari, 0.9),
                    "weak_" + m: np.mean(conf < 0.8),
                    "peerweak_" + m: peerweak(pj),
                    "undefined_" + m: np.isnan(peers).sum(),
                    "Jmed_" + m: np.median(J),
                    "large_J_" + m: J[data["large_group"]],
                    "large_Jlow_" + m: lower(gj[:, data["large_group"]]),
                }
            )
            if phase == "all":
                points[pair]["match_" + m] = conf
                points[pair]["peer_" + m] = peers
                for g in grp:
                    i = g["cluster"]
                    gr.append(
                        dict(
                            spec=s,
                            algorithm=ident[0],
                            k=ident[1],
                            model=m,
                            **g,
                            J=J[i],
                            J10=np.quantile(gj[:, i], 0.1),
                            J90=np.quantile(gj[:, i], 0.9),
                            medoid_uik=ids[md[i]],
                            profile=json.dumps(p[md[i]].tolist())
                        )
                    )
    raw = pd.DataFrame(rr)
    z = []
    ref = metrics["full", full]
    for (mode, s), pair in jobs.items():
        ident = pair[1]
        r = dict(metrics[pair], mode=mode, spec=s, algorithm=ident[0], k=ident[1])
        r["geometry"] = geometry(r, ref)
        r["large_compact"] = r["large_q95"] <= 0.05 or r["large_q95"] <= T - eps(T)
        r["large_stable"] = min(r["large_Jlow_" + m] for m in MODELS) >= 0.5
        r["peers_ok"] = max(r["peerweak_" + m] for m in MODELS) <= 0.5
        r["suitable"] = r["large_compact"] and r["large_stable"] and r["peers_ok"]
        for m in MODELS:

            def sample(spec, id_):
                return (
                    raw[
                        (raw.spec == spec)
                        & (raw.model == m)
                        & (raw.algorithm == id_[0])
                        & (raw.k == id_[1])
                    ]
                    .sort_values("rep")
                    .ari.to_numpy()
                )

            diff = sample(s, ident) - sample("full", full)
            rng = np.random.default_rng(9921)
            boot = rng.choice(diff, (20000, len(diff))).mean(1)
            r["delta_" + m] = diff.mean()
            r["lo_" + m], r["hi_" + m] = np.quantile(boot, [0.05 / 8, 1 - 0.05 / 8])
        r["gain"] = any(r["delta_" + m] >= 0.02 and r["lo_" + m] > 0 for m in MODELS)
        r["noninferior"] = all(r["lo_" + m] >= -0.02 for m in MODELS)
        train_viol = configs[s if mode == "adaptive" else "full"]["training_violations"]
        r["passed"] = (
            r["geometry"]
            and r["suitable"]
            and train_viol == 0
            and r["gain"]
            and r["noninferior"]
            and r["loss99"] <= 0.02
        )
        z.append(r)
    write(out, phase + "_summary", z)
    write(out, phase + "_repeats", raw)
    if phase == "all":
        write(out, "groups", gr)
        write(
            out,
            "points",
            pd.concat(
                [
                    d.assign(spec=s, algorithm=i[0], k=i[1])
                    for (s, i), d in points.items()
                ]
            ),
        )
    return pd.DataFrame(z)


def nested(c, tr, config, s, out, seed_offset=0):
    p = stage_a.shares(c)
    ident = tuple(config["specs"][s]["modes"]["balanced"])
    y, md = fit(dist(p, s), ident)
    largest = np.bincount(y).argmax()
    report = []
    groups = []
    points = {"row": np.arange(len(c))}
    for m in MODELS:
        peers = []
        gjs = []
        matches = []
        for rep in range(P["outer_repeats"]):
            counts = stage_a.draw(c, seed(P["seeds"]["outer"] + seed_offset, m, rep), m)
            pick = search(
                counts[tr],
                s,
                seed(P["seeds"]["inner_outer"] + seed_offset, m, rep * 100),
            )
            D = dist(stage_a.shares(counts), s)
            z, _ = fit(D, pick)
            ari, pj, gj = overlap(y, z)
            ok, _ = old.align(y, z)
            fixed_labels = z if pick == ident else fit(D, ident)[0]
            a0 = overlap(y, fixed_labels)[0]
            report.append(
                dict(
                    spec=s,
                    model=m,
                    rep=rep,
                    algorithm=pick[0],
                    k=pick[1],
                    changed=pick != ident,
                    ari=ari,
                    fixed_on_same_draw=a0,
                    delta_retuning=ari - a0,
                )
            )
            peers.append(pj)
            gjs.append(gj)
            matches.append(ok)
        J = np.array(gjs)
        pp = stage_a.peer_average(np.array(peers))
        match = np.mean(matches, axis=0)
        points["peer_" + m] = pp
        points["match_" + m] = match
        for g in range(len(md)):
            groups.append(
                dict(
                    spec=s,
                    model=m,
                    group=g,
                    J=J[:, g].mean(),
                    Jlow=lower(J[:, g]),
                    J10=np.quantile(J[:, g], 0.1),
                    largest=bool(g == largest),
                )
            )
    write(out, "nested_" + s, report)
    write(out, "nested_groups_" + s, groups)
    write(out, "nested_points_" + s, points)
    return pd.DataFrame(report), pd.DataFrame(groups), pd.DataFrame(points)


def run(tables, key, step):
    out = ROOT / "results" / key
    if step == "prepare":
        prepare(tables, key)
        return
    cfg = json.loads((out / "lock.json").read_text())
    f, c, p, names = read_data(tables, key)
    tr, te = panels(len(c))
    if step == "fixed":
        v5 = json.loads((out / "v5.json").read_text())
        fixed(c[te], f.uik.to_numpy()[te], cfg, out, "hold")
        fixed(c, f.uik.to_numpy(), cfg, out, "all", (v5["algorithm"], v5["k"]))
    if step == "nested":
        eligible = ["full"]
        hold = pd.read_csv(out / "hold_summary.csv")
        whole = pd.read_csv(out / "all_summary.csv")
        for s in cfg["specs"]:
            if s == "full":
                continue
            if all(
                table[(table["mode"] == "adaptive") & (table.spec == s)].iloc[0].passed
                for table in (hold, whole)
            ):
                eligible.append(s)
        for s in eligible:
            nested(c, tr, cfg, s, out)
    print(step, key, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tables")
    parser.add_argument("step", choices=["prepare", "fixed", "nested"])
    parser.add_argument("keys", nargs="+")
    args = parser.parse_args()
    for key in args.keys:
        run(args.tables, key, args.step)
