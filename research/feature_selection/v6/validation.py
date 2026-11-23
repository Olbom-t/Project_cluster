"""Independent noise draws for locked fixed/adaptive configurations."""

import json, sys, time
import numpy as np
import pandas as pd
from model import (
    PROTOCOL,
    KEYS,
    MODELS,
    assess,
    distributions,
    draw,
    old,
    path,
    peer_average,
    project,
    read,
    save,
    shares,
)


def valid_size(r):
    return (
        r["tiny"] <= 0.05
        and not r["giant"]
        and (r["largest"] <= 0.4 or r["large_q90"] <= 0.05)
        and r["own_ratio"] <= 0.70
        and r["sil"] > 0
    )


def check_phase(c, ids, cfg, weights, stage, out):
    p = shares(c)
    F = old.dist(p)
    specs = list(cfg["models"])
    full = cfg["models"]["full"]
    byspec = {
        s: {
            mode: (row["algorithm"], row["k"])
            for mode, row in [("fixed", full), ("adaptive", cfg["models"][s])]
        }
        for s in specs
    }
    base = {}
    rows = {}
    reps = []
    groupout = []
    pointout = []
    for s, picks in byspec.items():
        D = old.dist(project(p, s, weights))
        loss = old.pairloss(D, F)
        for a, k in set(picks.values()):
            y, md = old.fit(D, k, a)
            m = assess(F, y, md)
            base[s, a, k] = (y, md)
            rows[s, a, k] = dict(spec=s, algorithm=a, k=k, **m, **loss)
    for model in MODELS:
        num = PROTOCOL["draws_per_model_" + stage]
        buffers = {key: [] for key in base}
        for j in range(num):
            seed = (
                PROTOCOL["confirm_first_seed_" + stage] + 10000 * (model == "multi") + j
            )
            z = shares(draw(c, seed, model))
            for s, picks in byspec.items():
                D = old.dist(project(z, s, weights))
                for a, k in set(picks.values()):
                    t = time.perf_counter()
                    yy, _ = old.fit(D, k, a)
                    y, _ = base[s, a, k]
                    ari, matched, peers, jac = distributions(y, yy)
                    buffers[s, a, k].append((matched, peers, jac, ari))
                    reps.append(
                        dict(
                            spec=s,
                            algorithm=a,
                            k=k,
                            model=model,
                            rep=j,
                            ari=ari,
                            seconds=time.perf_counter() - t,
                        )
                    )
        for ident, b in buffers.items():
            s, a, k = ident
            y, md = base[ident]
            matched, peers, jacs, aris = map(np.stack, zip(*b))
            conf = matched.mean(0)
            pj = peer_average(peers)
            J = jacs.mean(0)
            finite = np.isfinite(pj)
            row = rows[ident]
            row.update(
                {
                    model: aris.mean(),
                    "sd_" + model: aris.std(ddof=1),
                    "q10_" + model: np.quantile(aris, 0.1),
                    "q90_" + model: np.quantile(aris, 0.9),
                    "weak_" + model: np.mean(conf < 0.8),
                    "peerweak_"
                    + model: np.mean(pj[finite] < 0.5) if finite.any() else np.nan,
                    "bothweak_"
                    + model: (
                        np.mean((pj[finite] < 0.5) & (conf[finite] < 0.8))
                        if finite.any()
                        else np.nan
                    ),
                    "peer_missing_" + model: np.sum(~finite),
                    "Jmed_" + model: np.median(J),
                    "Jmin_" + model: J.min(),
                }
            )
            for g, m in enumerate(md):
                groupout.append(
                    dict(
                        spec=s,
                        algorithm=a,
                        k=k,
                        model=model,
                        group=g,
                        medoid=ids[m],
                        n=sum(y == g),
                        J=J[g],
                        J10=np.quantile(jacs[:, g], 0.1),
                        J90=np.quantile(jacs[:, g], 0.9),
                        profile=json.dumps(p[m].tolist()),
                    )
                )
            if stage == "all":
                pointout.extend(
                    dict(
                        spec=s,
                        algorithm=a,
                        k=k,
                        model=model,
                        uik=i,
                        group=int(g),
                        match=f,
                        peer=j,
                        own_full_TV=F[ix, md[g]],
                    )
                    for ix, (i, g, f, j) in enumerate(zip(ids, y, conf, pj))
                )
    raw = pd.DataFrame(reps)
    output = []
    for mode in ["fixed", "adaptive"]:
        ref = rows["full", full["algorithm"], full["k"]]
        baseline = raw.query('spec=="full"').pivot(
            index="rep", columns="model", values="ari"
        )
        for s, picks in byspec.items():
            a, k = picks[mode]
            r = dict(rows[s, a, k])
            r["mode"] = mode
            rr = raw[(raw.spec == s) & (raw.algorithm == a) & (raw.k == k)].pivot(
                index="rep", columns="model", values="ari"
            )
            for model in MODELS:
                delta = (rr[model] - baseline[model]).to_numpy()
                rng = np.random.default_rng(77412)
                means = rng.choice(delta, (20000, len(delta))).mean(1)
                level = 0.05 / (4 * max(1, len(specs) - 1))
                r["delta_" + model] = delta.mean()
                r["lower_" + model], r["upper_" + model] = np.quantile(
                    means, [level, 1 - level]
                )
            r["geometry"] = (
                r["own"] <= ref["own"] + min(0.005, 0.05 * max(ref["own"], 0.02))
                and r["q95"] <= ref["q95"] + min(0.01, 0.10 * max(ref["q95"], 0.05))
                and r["sil"] >= ref["sil"] - 0.02
            )
            r["suitable"] = (
                valid_size(r) and max(r["peerweak_multi"], r["peerweak_hyper"]) <= 0.5
            )
            r["gain"] = any(
                r["delta_" + m] >= PROTOCOL["ari_practical_gain"]
                and r["lower_" + m] > 0
                for m in MODELS
            )
            r["noninferior"] = all(
                r["lower_" + m] >= -PROTOCOL["ari_noninferiority"] for m in MODELS
            )
            r["passes"] = (
                r["geometry"]
                and r["suitable"]
                and r["gain"]
                and r["noninferior"]
                and r["loss99"] <= PROTOCOL["loss99_ceiling"]
                and not (cfg["models"][s] if mode == "adaptive" else full)["compromise"]
            )
            output.append(r)
    for n, data in [
        ("summary", output),
        ("repeats", reps),
        ("groups", groupout),
        ("points", pointout),
    ]:
        if len(data):
            save(out / (stage + "_" + n + ".csv"), data)


def run(tables, key):
    out = path(key)
    cfg = json.loads((out / "stageA.json").read_text())
    frame, c, p, _ = read(tables, key)
    tr, te = old.split(len(c))
    w = old.reliability_weights(p[tr], c[tr].sum(1))
    for stage, ix in [("hold", te), ("all", np.arange(len(c)))]:
        check_phase(c[ix], frame.uik.to_numpy()[ix], cfg, w, stage, out)
        print(key, stage, flush=True)


if __name__ == "__main__":
    for key in sys.argv[2:] or KEYS:
        run(sys.argv[1], key)
