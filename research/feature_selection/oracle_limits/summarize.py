from real import *
from scipy.stats import binomtest


def collect(paths):
    return pd.concat([csv(f) for f in sorted(paths)], ignore_index=True)


def verdict(lo, hi, sd):
    if sd < 1e-12:
        return "постоянно в серии"
    return (
        "улучшение"
        if lo > 0.02
        else "ухудшение"
        if hi < -0.02
        else "эквивалентность"
        if lo >= -0.02 and hi <= 0.02
        else "неопределённость"
    )


def synth_tables():
    locks = csv(ROOT / "locked.csv").set_index("sc")
    outcomes = []
    ceilings = []
    properties = []
    for file in sorted((ROOT / "out/1").glob("*.csv")):
        x = csv(file)
        sc, j = map(int, file.stem.split("_"))
        fix = locks.loc[sc]
        v = x[x.alg == fix.alg]
        b = v[v.full].iloc[0]
        r = v[~v.full]
        locked = r[r.s == fix.s].iloc[0]
        known = v[v.known].iloc[0]
        best = r.sort_values(
            ["ARI", "latent_loss", "s"], ascending=[False, True, True]
        ).iloc[0]
        for algo, g in x.groupby("alg"):
            bb = g[g.full].iloc[0]
            rr = g[~g.full].assign(worst_HM=lambda df: df[["H", "M"]].min(axis=1))
            for obj, asc in [
                ("ARI", False),
                ("latent_loss", True),
                ("latent_mse", True),
                ("worst_HM", False),
                ("Q", True),
                ("C10", False),
                ("dim", True),
            ]:
                if obj == "ARI" and sc == 14:
                    continue
                win = rr.sort_values([obj, "s"], ascending=[asc, True]).iloc[0]
                ceilings.append(
                    dict(
                        sc=sc,
                        rep=j,
                        objective=obj,
                        alg=algo,
                        s=win.s,
                        ARI=win.ARI,
                        gain=win.ARI - bb.ARI,
                        Q=win.Q,
                        C10=win.C10,
                        H=win.H,
                        M=win.M,
                        latent_loss=win.latent_loss,
                        latent_mse=win.latent_mse,
                        dim=win.dim,
                    )
                )
        ward = x[x.alg == "ward"]
        wf = ward[ward.full].iloc[0]
        wl = ward[ward.s == fix.s].iloc[0]
        outcomes.append(
            dict(
                sc=sc,
                rep=j,
                k=b.k,
                d=b.d,
                space=len(r),
                full_ARI=b.ARI,
                known_ARI=known.ARI,
                known_gain=known.ARI - b.ARI,
                known_loss=known.latent_loss,
                known_obs_mse=known.obs_mse,
                known_latent_mse=known.latent_mse,
                base_latent_mse=b.latent_mse,
                locked_s=fix.s,
                locked_ARI=locked.ARI,
                locked_gain=locked.ARI - b.ARI,
                oracle_s=best.s,
                oracle_ARI=best.ARI,
                ceiling_gain=best.ARI - b.ARI,
                bank=best.bank,
                bank_gain=r[r.bank].ARI.max() - b.ARI,
                ward_full=wf.ARI,
                ward_locked=wl.ARI,
                ward_gain=wl.ARI - wf.ARI,
                ward_ceiling=ward[~ward.full].ARI.max() - wf.ARI,
            )
        )
        raw, p, z, info = generate(sc, j, 1)
        D = old.exact_matrix(raw, old.atom(raw.shape[1]))
        n = raw.sum(1)
        tv = pdist(p, "cityblock") / 2
        row = dict(
            sc=sc,
            rep=j,
            N50=np.median(n),
            N10=np.quantile(n, 0.1),
            N90=np.quantile(n, 0.9),
            d=len(p[0]),
            observed_TV50=np.median(D[np.triu_indices(len(n), 1)]),
            noise_TV=np.abs(raw / n[:, None] - p).sum(1).mean() / 2,
        )
        if z is not None:
            a, bj = np.triu_indices(len(z), 1)
            within = z[a] == z[bj]
            g = old.geometry(old.order_matrix(D), z.astype(int), int(z.max() + 1), True)
            # Empty cells in a rare realised sample are skipped by geometry.
            yp = old.fit(squareform(tv), (fix.alg, int(b.k)))[0]
            row.update(
                within=np.mean(tv[within]),
                between=np.mean(tv[~within]),
                latent_full_ARI=old.overlap(z, yp)[0],
                truth_Q=g["q"],
                truth_C10=g["c10"],
            )
        properties.append(row)
    y = pd.DataFrame(outcomes)
    props = pd.DataFrame(properties)
    summary = []
    for sc, g in y.groupby("sc"):
        delta = g.locked_gain
        se = delta.std() / np.sqrt(len(g))
        half = t.ppf(1 - 0.025 / (len(SC) - 1), len(g) - 1) * se
        mu = delta.mean()
        summary.append(
            dict(
                sc=sc,
                condition=SC[sc],
                n=len(g),
                d=g.d.iloc[0],
                space_min=g.space.min(),
                space_max=g.space.max(),
                alg=locks.loc[sc, "alg"],
                locked=locks.loc[sc, "s"],
                dev=locks.loc[sc, "dev_gain"],
                full=g.full_ARI.mean(),
                known=g.known_gain.mean(),
                locked_gain=mu,
                lo=mu - half,
                hi=mu + half,
                status="нет дискретных типов"
                if sc == 14
                else verdict(mu - half, mu + half, delta.std()),
                oracle=g.ceiling_gain.mean(),
                ward_gain=g.ward_gain.mean(),
                ward_oracle=g.ward_ceiling.mean(),
                oracle_match=(g.locked_s == g.oracle_s).mean() if sc != 14 else np.nan,
                positive=(delta > 0.02).sum() if sc != 14 else np.nan,
            )
        )
    return y, pd.DataFrame(summary), pd.DataFrame(ceilings), props


def automatic_tables(y):
    base = ROOT / "auto/-1"
    choices = collect(base.glob("*/choices.csv"))
    cand = collect(base.glob("*/candidates.csv"))
    factors = collect(base.glob("*/factor.csv"))
    records = []
    noms = []
    for (sc, j), fac in factors.groupby(["sc", "rep"]):
        if sc == 14:
            continue
        v = y[(y.sc == sc) & (y.rep == j)].iloc[0]
        m = csv(ROOT / f"out/1/{sc:02}_{j:02}.csv")
        alg = fac[fac.change == "known_k_fixed_alg"].alg.iloc[0]
        r = m[(m.alg == alg) & ~m.full].set_index("s")
        b = v.full_ARI
        cc = choices[
            (choices.sc == sc) & (choices.rep == j) & (choices["mode"] == "adaptive")
        ]
        raw = cand[(cand.sc == sc) & (cand.rep == j) & (cand["mode"] == "adaptive")]
        for ar in cc.itertuples():
            ss = [s for s in ar.nom.split("|") if s in r.index]
            # At d>5 some automatic compositions can lie outside the candidate screen (notably A).
            vals = [r.loc[s, "ARI"] for s in ss]
            missing = [
                s
                for s in ar.nom.split("|")
                if s not in set(r.index) and s != old.name(old.atom(int(v.d)))
            ]
            if missing:
                c, p, z, _ = generate(sc, j, 1)
                for s in missing:
                    vals.append(
                        old.overlap(
                            z,
                            old.fit(old.exact_matrix(c, old.spec(s)), (alg, int(v.k)))[
                                0
                            ],
                        )[0]
                    )
            ars = raw[raw.arm == ar.arm]
            noms.append(
                dict(
                    sc=sc,
                    rep=j,
                    arm=ar.arm,
                    nom_gain=max(vals) - b if vals else 0.0,
                    nom_count=ar.n_nom,
                    adaptive_nom_gain=(ars.true_ARI - ars.base_truth).max()
                    if len(ars)
                    else 0.0,
                    final_gain=ar.truth - ar.base_truth,
                    accepted=ar.reduced,
                    final_harm=ar.truth < ar.base_truth - 0.02,
                    truth=ar.truth,
                )
            )
        useful = set(r[r.ARI > b + 0.02].index)
        bank = set(r[r.bank].index)
        bnom = set(cc[cc.arm == "B0"].iloc[0].nom.split("|"))
        u_nom = useful & bnom
        forced = raw[raw.arm == "oracle_file"].iloc[0]
        subset = raw[(raw.arm == "B0") & raw.s.isin(u_nom)]
        good = subset[subset.true_ARI > subset.base_truth + 0.02]
        bf = cc[cc.arm == "B0"].iloc[0]
        stages = [
            bool(useful),
            bool(useful & bank),
            bool(u_nom),
            bool(len(good)),
            bool(good.accept.any()),
            bool(bf.reduced and bf.truth > bf.base_truth + 0.02),
        ]
        assert not any(stages[j] and not stages[j - 1] for j in range(1, 5))
        reason = next(
            (
                txt
                for txt, ok in zip(
                    [
                        "нет найденного выигрыша",
                        "вне банка",
                        "потеря на номинации",
                        "потеря после выбора структуры",
                        "отказ подтверждения",
                        "разрешение между допусками",
                    ],
                    stages,
                )
                if not ok
            ),
            "реализован",
        )
        records.append(
            dict(
                sc=sc,
                rep=j,
                primary=reason,
                oracle_s=v.oracle_s,
                oracle_gain=v.ceiling_gain,
                best_in_bank=v.bank_gain,
                best_nominated=max(
                    [r.loc[s, "ARI"] - b for s in bnom if s in r.index] or [np.nan]
                ),
                any_useful=stages[0],
                bank=stages[1],
                nom=stages[2],
                structure=stages[3],
                admit=stages[4],
                final=stages[5],
                forced_truth_gain=forced.true_ARI - forced.base_truth,
                forced_shape=forced.cluster,
                forced_abs=forced.absolute,
                forced_NI=forced.status,
                forced_accept=forced.accept,
                forced_H=forced.H,
                forced_M=forced.M,
                forced_gain=forced.gain,
                forced_geo=forced.geo,
            )
        )
    rep = (
        collect((ROOT / "auto").glob("[0-3]/*/choices.csv"))
        .query("mode=='adaptive' and arm=='B0'")
        .copy()
    )
    original = choices.query("rep==0 and mode=='adaptive' and arm=='B0'").set_index(
        "sc"
    )
    rep["same_s"] = [row.s == original.loc[row.sc, "s"] for row in rep.itertuples()]
    rep["same_nom"] = [
        set(row.nom.split("|")) == set(original.loc[row.sc, "nom"].split("|"))
        for row in rep.itertuples()
    ]
    return choices, cand, factors, pd.DataFrame(records), pd.DataFrame(noms), rep


def real_tables(stability=False):
    grid = collect((ROOT / "real").glob("*/grid.csv"))
    paired = collect(
        (ROOT / "real").glob("*/stability_check.csv" if stability else "*/paired.csv")
    )
    historical = csv(FS / "tables/Кандидаты.csv")
    local = csv(LG / "tables/Проверка кандидатов Б.csv")
    historical = historical[historical.file < 200]
    local = local[local.file < 21]
    archive = pd.concat(
        [
            historical[historical.file < 21].assign(study="FS12"),
            local.assign(study="LG1"),
            collect((LG / "results/control").glob("*.csv"))
            .query("file<21")
            .assign(study="LG1-budget"),
        ],
        ignore_index=True,
    )
    baseline = csv(FS / "BASELINE_20.csv").set_index("ID")
    records = []
    intervals = []
    for i, g in grid.groupby("file"):
        full = g[g.full].iloc[0]
        red = g[~g.full]
        v = paired[paired.file == i]
        s = v.iloc[0].s
        win = red[red.s == s].iloc[0]
        means = []
        diff = []
        for m in ["hyper", "multi"]:
            b = (
                v[(v.role == "base") & (v.model == m)]
                .sort_values("rep")[["ARI", "J"]]
                .to_numpy()
            )
            a = (
                v[(v.role == "candidate") & (v.model == m)]
                .sort_values("rep")[["ARI", "J"]]
                .to_numpy()
            )
            diff.append(a - b)
            means.append(a.mean(0))
        ds = np.asarray(diff)
        state, lo, hi, gain = old.status(ds, 1, 32, looks=1)
        corrected, lc, hc, gc = old.status(ds, 40, 32, looks=1)
        for h, m in enumerate(["hyper", "multi"]):
            for j, metric in enumerate(["ARI", "J"]):
                intervals.append(
                    dict(
                        file=i,
                        s=s,
                        model=m,
                        metric=metric,
                        delta=ds[h, :, j].mean(),
                        lo=lo[h, j],
                        hi=hi[h, j],
                        sim_lo=lc[h, j],
                        sim_hi=hc[h, j],
                    )
                )
        f, raw, ids, _, _ = load(i)
        c, order = old.canonical(raw, ids)
        ms = old.backmap(old.spec(s), order)
        bk = (full.alg, int(full.k))
        F = old.exact_matrix(c, old.atom(c.shape[1]))
        o = old.order_matrix(F)
        a = old.fit(F, bk)[0]
        b = old.fit(old.exact_matrix(c, ms), bk)[0]
        dd = (
            old.geometry(o, b, bk[1], True)["jq"]
            - old.geometry(o, a, bk[1], True)["jq"]
        )
        del F, o
        upper = win.Q - full.Q + t.ppf(1 - 0.05 / len(red), 7) * np.sqrt(7) * dd.std()
        rec = old.reconstruct(c, ms)
        support = means[0][0] >= 0.5 and means[1][0] > 0
        shape = win.viol == 0 and upper <= old.v.eps(full.Q)
        benefit = (
            upper < -old.v.eps(full.Q) or gc or (win.maxloss <= 0.02 and rec <= 0.02)
        )
        adm = archive[(archive.file == i) & (archive["mode"] == "adaptive")]
        records.append(
            dict(
                file=i,
                name=baseline.loc[i, "массив"],
                n=int(full.n),
                d=int(full.d),
                k=int(full.k),
                alg=full.alg,
                reductions=len(red),
                scope="исчерпывающий при фиксированной структуре"
                if full.d == 4
                else "проверенный банк",
                Q0=full.Q,
                C0=full.C10,
                sil0=full.sil,
                min_Q=red.Q.min(),
                max_C=red.C10.max(),
                max_sil=red.sil.max(),
                min_loss=red.maxloss.min(),
                max_adaptive_C=adm.c10.max(),
                arch_accept=adm.accept.sum(),
                arch_s=adm.s.nunique(),
                selected=s,
                dim=win.dim,
                Q=win.Q,
                delta_Q=win.Q - full.Q,
                C10=win.C10,
                delta_sil=win.sil - full.sil,
                loss=win.maxloss,
                reconstruction=rec,
                q_upper_adjusted=upper,
                shape=shape,
                absolute=bool(win.absolute),
                stability=state,
                corrected=corrected,
                gain=bool(gc),
                support=support,
                relative=bool(shape and corrected == "NI" and support),
                benefit=benefit,
                all_gates=bool(
                    shape and corrected == "NI" and support and win.absolute and benefit
                ),
            )
        )
    return grid, pd.DataFrame(records), pd.DataFrame(intervals), archive


def diagnostics():
    from scipy.stats import spearmanr

    cor = []
    mom = []
    hard = []
    for sc in range(len(SC)):
        for j in range(4):
            c, p, z, _ = generate(sc, j, 1)
            if z is None:
                continue
            tab = csv(ROOT / f"out/1/{sc:02}_{j:02}.csv")
            alg = csv(ROOT / "locked.csv").set_index("sc").loc[sc, "alg"]
            tab = tab[(tab.alg == alg) & ~tab.full].copy()
            props = c / c.sum(1, keepdims=True)
            N = c.sum(1)

            def test(s):
                mask = old.spec(s)
                v = np.column_stack(
                    [
                        p[:, [k for k in range(p.shape[1]) if b >> k & 1]].sum(1)
                        for b in mask
                    ]
                )
                centers = np.array(
                    [
                        v[z == k].mean(0) if np.any(z == k) else v.mean(0)
                        for k in range(z.max() + 1)
                    ]
                )
                between = ((centers[z] - v.mean(0)) ** 2).sum(1).mean()
                within = ((v - centers[z]) ** 2).sum(1).mean()
                noise = ((v * (1 - v)).sum(1) / N).mean()
                return between / max(1e-12, within + noise), pdist(
                    centers[np.unique(z)], "cityblock"
                ).min() / 2

            tab[["signal_to_noise", "min_separation"]] = [test(s) for s in tab.s]
            for x in [
                "signal_to_noise",
                "min_separation",
                "latent_loss",
                "obs_mse",
                "latent_mse",
                "H",
                "M",
                "Q",
                "sil",
            ]:
                if (
                    tab.ARI.max() - tab.ARI.min() > 1e-10
                    and tab[x].max() - tab[x].min() > 1e-10
                ):
                    cor.append(
                        dict(
                            sc=sc,
                            rep=j,
                            measure=x,
                            rho=spearmanr(tab[x], tab.ARI).statistic,
                        )
                    )
            q = tab.sort_values(
                ["ARI", "latent_loss", "s"], ascending=[False, True, True]
            ).iloc[0]
            mom.append(
                dict(
                    sc=sc,
                    rep=j,
                    s=q.s,
                    ratio=q.signal_to_noise,
                    separation=q.min_separation,
                    ARI=q.ARI,
                )
            )
            if sc in (10, 11, 13):
                for tag, s in [
                    ("full", old.atom(c.shape[1])),
                    ("oracle", old.spec(q.s)),
                ]:
                    y = old.fit(old.exact_matrix(c, s), (alg, len(np.unique(z))))[0]
                    a, b = np.triu_indices(len(z), 1)
                    sub = (z[a] // 2 == z[b] // 2) & (z[a] % 2 != z[b] % 2)
                    hard.append(
                        dict(
                            sc=sc,
                            rep=j,
                            arm=tag,
                            fine=old.overlap(z, y)[0],
                            coarse=old.overlap(z // 2, y)[0],
                            distinct_subtypes_separated=(y[a[sub]] != y[b[sub]]).mean(),
                        )
                    )
    return pd.DataFrame(cor), pd.DataFrame(mom), pd.DataFrame(hard)
