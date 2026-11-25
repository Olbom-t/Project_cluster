from study import *
from itertools import combinations
from scipy.stats import spearmanr
from metrics10 import deformation


def candidates(c, ref):
    d = c.shape[1]
    bits = old.atom(d)
    checked, short, _ = old.search(c)
    bank = checked if d <= 6 else short
    bank = sorted(s for s in bank if old.coords(s, d) < d - 1 and old.coords(s, d) > 0)
    pilots = {}
    meta = []
    p = old.panel(len(c), 384)
    a = c[p]
    base = next(r for r in grids(c, bits)[0] if key(r) == key(ref))
    for s in bank:
        rows, _ = grids(c, s)
        pilots[s] = (next(r for r in rows if key(r) == key(ref)), setting(rows)[0])
        for j, r in enumerate(pilots[s]):
            violations = sum(
                [
                    r["q"] > base["q"] + old.v.eps(base["q"]),
                    r["c10"] < base["c10"] - 0.02,
                    r["sil"] < base["sil"] - 0.02,
                    r["H"] < base["H"] - 0.02,
                    r["M"] < base["M"] - 0.02,
                ]
            )
            meta.append(
                dict(
                    s=s,
                    arm=j,
                    viol=violations,
                    dim=old.coords(s, d),
                    loss=old.losses(a, s)["loss99"],
                    H=r["H"],
                    M=r["M"],
                    c10=r["c10"],
                )
            )
    winners = set()
    for arm in (0, 1):
        options = [r for r in meta if r["arm"] == arm]
        if options:
            for criterion in (
                lambda r: (r["viol"], r["dim"], r["loss"], r["s"]),
                lambda r: (r["viol"], -min(r["H"], r["M"]), r["loss"], r["s"]),
            ):
                winners.add(min(options, key=criterion)["s"])
    return sorted(winners), meta


def run(i, m=None, j=0, *, decisions_only=False, prepared=None, synthetic=None):
    code = f"{i:02}"
    if synthetic is None:
        f, c, ids = old.data(code)
    else:
        sc, rep = synthetic
        c, truth, blocks = generate(sc, rep)
        ids = list(map(str, range(c.shape[1])))
        code = f"S{sc}_{rep}"
    c, order = old.canonical(c, ids)
    if m:
        c = old.draw(c, 8121000 + i * 1000 + j + 100000 * (m == "multi"), m)
        ids = [ids[x] for x in order]
        c, reorder = old.canonical(c, ids)
        order = [order[x] for x in reorder]
    tag = code if not m else f"{code}_{m}_{j:02}"
    bits = old.atom(c.shape[1])
    if prepared is None:
        base_rows, base_labels = evaluate(c)
        ref = setting(base_rows)[0]
        finalists, meta = candidates(c, ref)
    else:
        ref, base_labels, finalists, meta = prepared
    bk = key(ref)
    by = base_labels[bk]
    if not m and synthetic is None:
        assert np.array_equal(by + 1, pd.read_csv(OUT / "labels" / f"{code}.csv").full)
    original = lambda s: old.name(old.remap(s, order))
    if not m and synthetic is None:
        save("B_screen", code, [dict(r, s=original(r["s"])) for r in meta])
    configs = {}
    arms = {}
    for s in finalists:
        rows, labels = evaluate_outer(c, bk, s) if decisions_only else evaluate(c, s)
        obs = old.losses(c, s)
        rec = old.reconstruct(c, s)
        for mode, r in [
            ("fixed", next(z for z in rows if key(z) == bk)),
            ("adaptive", setting(rows)[0]),
        ]:
            idx = (s, *key(r))
            arms[s, mode] = idx
            configs[idx] = (r, labels[key(r)], obs, rec)
    M = max(1, len(configs))
    active = set(configs)
    record = {}
    deltas = defaultdict(lambda: [[], []])
    scores = defaultdict(lambda: [[], []])
    for idx, (r, y, obs, rec) in configs.items():
        upper = (
            r["q"]
            - ref["q"]
            + old.quantile(7, 0.05 / M) * np.sqrt(7) * (r["jq"] - ref["jq"]).std()
        )
        checks = [
            upper <= old.v.eps(ref["q"]),
            r["c10"] >= ref["c10"] - 0.02,
            r["sil"] >= ref["sil"] - 0.02,
            r["bigq"] <= ref["bigq"] + old.v.eps(ref["bigq"]),
            r["worst"] <= ref["worst"] + old.v.eps(ref["worst"]),
        ]
        record[idx] = dict(
            s=original(idx[0]),
            alg=r["alg"],
            k=r["k"],
            dim=old.coords(idx[0], c.shape[1]),
            **{
                a: r[a]
                for a in (
                    "q",
                    "median",
                    "q90",
                    "c5",
                    "c10",
                    "c15",
                    "c20",
                    "bigq",
                    "worst",
                    "sil",
                )
            },
            cluster=all(checks),
            failed=",".join(
                s for s, b in zip(["q", "c10", "sil", "big", "worst"], checks) if not b
            ),
            absolute=r["c10"] >= 0.90,
            geo=obs["maxloss"] <= 0.02 and rec <= 0.02,
            maxloss=obs["maxloss"],
            loss99=obs["loss99"],
            reconstruction=rec,
            q_upper=upper,
            ari_base=old.overlap(by, y)[0],
        )
    if decisions_only:
        for idx in list(active):
            rr = record[idx]
            if not (rr["absolute"] and rr["cluster"]):
                rr.update(status="excluded_by_shape", accept=False, reps=0)
                active.remove(idx)
    prev = 0
    for R in (12, 32, 96):
        if not active:
            break
        for h, model in enumerate(("hyper", "multi")):
            for z in range(prev, R):
                x = old.draw(c, 6321800 + 100000 * h + z, model)
                yy = old.fit(old.exact_matrix(x, bits), bk)[0]
                ari, peer, _ = old.overlap(by, yy)
                base_score = np.array([ari, np.nan_to_num(peer).mean()])
                for s in sorted({idx[0] for idx in active}):
                    D = old.exact_matrix(x, s)
                    for alg in ("medoids", "hierarchy"):
                        ks = sorted(idx[2] for idx in active if idx[:2] == (s, alg))
                        if not ks:
                            continue
                        for ident, (y, _) in old.v.fit_grid(D, ks, [alg]):
                            idx = (s, *ident)
                            ar, pe, _ = old.overlap(configs[idx][1], y)
                            score = np.array([ar, np.nan_to_num(pe).mean()])
                            deltas[idx][h].append(score - base_score)
                            scores[idx][h].append(score)
        for idx in list(active):
            rec = record[idx]
            delta = np.array(deltas[idx])
            state, lo, hi, gain = old.status(delta, M, R)
            savg = np.mean(scores[idx], axis=1)
            rec.update(
                status=state,
                reps=R,
                gain=gain,
                H=savg[0, 0],
                M=savg[1, 0],
                deltaH=delta[0, :, 0].mean(),
                deltaM=delta[1, :, 0].mean(),
                lowerH=lo[0, 0],
                lowerM=lo[1, 0],
                min_lo=lo.min(),
            )
            rec["accept"] = bool(
                rec["absolute"]
                and rec["cluster"]
                and state == "NI"
                and rec["H"] >= 0.5
                and rec["M"] > 0
                and (rec["geo"] or gain or rec["q_upper"] < -old.v.eps(ref["q"]))
            )
            if state != "uncertain" or not (rec["absolute"] and rec["cluster"]):
                active.remove(idx)
        prev = R
    choices = []
    records = []
    for mode in ("fixed", "adaptive"):
        options = []
        for s in finalists:
            idx = arms[s, mode]
            r = record[idx]
            records.append(dict(mode=mode, **r))
            if r["accept"]:
                options.append(s)
        chosen = (
            min(
                options,
                key=lambda s: (
                    old.coords(s, c.shape[1]),
                    record[arms[s, mode]]["loss99"],
                    s,
                ),
            )
            if options
            else bits
        )
        row = (
            record[arms[chosen, mode]]
            if options
            else dict(alg=bk[0], k=bk[1], q=ref["q"], c10=ref["c10"], geo=True)
        )
        choices.append(
            dict(
                mode=mode,
                s=original(chosen),
                dim=old.coords(chosen, c.shape[1]),
                reduced=bool(options),
                alg=row["alg"],
                k=row["k"],
                q=row["q"],
                c10=row["c10"],
                nominated=len(finalists),
                search_pool=len(meta) // 2,
                geo=row["geo"],
            )
        )
        if synthetic is not None:
            primary = configs[arms[chosen, mode]][1] if options else by
            choices[-1].update(
                old.evaluation(
                    old.remap(chosen, order), truth, primary, c.shape[1], blocks
                )
            )
            choices[-1].update(base_c10=ref["c10"], base_q=ref["q"], base_k=ref["k"])
        elif not m:
            primary = configs[arms[chosen, mode]][1] if options else by
            save(
                "B_labels",
                code + "_" + mode,
                f[["source_line", "uik"]].assign(label=primary + 1),
            )
        else:
            ref_b = (
                pd.read_csv(OUT / "B_labels" / f"{code}_{mode}.csv").label.to_numpy()
                - 1
            )
            chosen_y = configs[arms[chosen, mode]][1] if options else by
            choices[-1]["ari_procedure"] = old.overlap(ref_b, chosen_y)[0]
    if synthetic is not None:
        save("B_synthetic_candidates", tag, records)
        save("B_synthetic", tag, choices)
    else:
        save("B_candidates", tag, records)
        save("B_choices", tag, choices)


def rostov():
    f, c, ids = old.data("11")
    base = pd.read_csv(OUT / "decisions/11.csv").iloc[0]
    refmat = old.exact_matrix(c, old.spec("1040.3014.12329"))
    ui, uj = np.triu_indices(len(c), 1)
    baseD = old.exact_matrix(c, old.atom(c.shape[1]))
    o = old.order_matrix(baseD)
    ident = (base.alg, int(base.k))
    refy = old.fit(refmat, ident)[0]
    hist = pd.read_csv(HERE.parent / "v11/EXTERNAL.csv", dtype={"s": str})
    subsets = hist[
        (hist.kind == "B") & hist.file.str.startswith("11-") & hist.reduced
    ].s.value_counts()
    ans = []
    for st, n in subsets.items():
        s = old.spec(st)
        D = old.exact_matrix(c, s)
        y = old.fit(D, ident)[0]
        g = old.geometry(o, y, ident[1])
        delta = abs(D[ui, uj] - refmat[ui, uj])
        arrays = []
        for cfg in [ident, ("medoids", 3)]:
            ar = old.overlap(old.fit(refmat, cfg)[0], old.fit(D, cfg)[0])[0]
            arrays.append(ar)
        ans.append(
            dict(
                s=st,
                frequency=n,
                k=ident[1],
                q95=g["q"],
                c10=g["c10"],
                distance_q99=np.quantile(delta, 0.99),
                distance_max=delta.max(),
                ari_detail=arrays[0],
                ari_coarse=arrays[1],
                equiv=arrays[0] >= 0.98 and delta.max() <= 0.02 + 1e-12,
            )
        )
    save("controls", "rostov", ans)
