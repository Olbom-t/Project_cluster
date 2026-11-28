from common_fs import *
from check_repeats import precision_choice
from truth_checks import assess, ablate
from scipy.stats import binomtest

ARMS = ("B0", "R", "L", "mean", "variance")
SCENARIOS = [
    "Точное дублирование",
    "Почти пропорциональный блок",
    "Малый шумовой блок",
    "Слабый подтип",
    "Редкий подтип",
    "Перекрёстные различия",
    "Непрерывный градиент",
    "Два неравных типа",
]
TABS = ROOT / "tables"


def collect(root, pattern="*.csv"):
    fs = sorted(root.glob(pattern))
    return (
        pd.concat([pd.read_csv(p, dtype={"s": str}) for p in fs], ignore_index=True)
        if fs
        else pd.DataFrame()
    )


def trues(s):
    return s.astype("boolean").fillna(False).astype(bool)


def explain(s, names):
    groups = old.spec(s)
    missing = ((1 << len(names)) - 1) ^ sum(groups)

    def nm(b):
        return " + ".join(names[j] for j in range(len(names)) if b >> j & 1)

    return (
        " | ".join(nm(b) for b in groups if b.bit_count() == 1),
        " | ".join(nm(b) for b in groups if b.bit_count() > 1),
        nm(missing),
    )


def build():
    tables = {}
    baseline = pd.read_csv(ROOT / "BASELINE_20.csv")
    names = dict(zip(baseline.ID, baseline.массив))
    tables["База 20"] = baseline
    results = pd.concat(
        [collect(OUTPUT / arm / "summary") for arm in ARMS], ignore_index=True
    )
    results.loc[results.arm.isin(["mean", "variance"]), "bank"] = 1
    ptab = collect(OUTPUT / "P" / "summary")
    candr = []
    labels = []
    p_deploy = []
    contrast = []
    for i in IDS:
        f, c, ids, p, z = load(i)
        b = read("summary", i, "B0").iloc[0]
        n = len(c)
        bits = old.name(old.atom(len(ids)))
        a, order = old.canonical(c, ids)
        by = pd.read_csv(OUTPUT / "B0" / "labels" / f"{i:02}.csv").full.to_numpy() - 1
        labs = f[["source_line", "uik"]].copy()
        labs.insert(0, "file", i)
        labs["полный"] = by + 1
        pr = precision_choice(i)
        pr_s = str(pr["s"])
        pr_k = int(pr["k"])
        py = (
            by
            if pr_s == bits
            else old.fit(
                old.exact_matrix(a, old.backmap(old.spec(pr_s), order)),
                (pr["alg"], pr_k),
            )[0]
        )
        real = i < 100
        pdim = old.coords(old.spec(pr_s), len(ids))
        prq = b.base_Q if pr_s == bits else pr["q"]
        prc = b.base_C if pr_s == bits else pr["c10"]
        pp = dict(
            file=i,
            arm="P",
            n=n,
            d=len(ids),
            base_alg=b.base_alg,
            base_k=b.base_k,
            base_Q=b.base_Q,
            base_C=b.base_C,
            s=pr_s,
            dim=pdim,
            reduced=pr_s != bits,
            alg=pr["alg"],
            k=pr_k,
            Q=prq,
            C=prc,
            ARI_base=old.overlap(by, py)[0],
        )
        if not real:
            filt = old.spec(pr_s)
            lat = np.column_stack(
                [
                    p[:, [j for j in range(len(ids)) if block >> j & 1]].sum(1)
                    for block in filt
                ]
            )
            l = (pdist(p, "cityblock") - pdist(lat, "cityblock")).max() / 2
            ga = adjusted_rand_score(z, py) if z is not None else np.nan
            pp.update(
                sc=(i - 100) // 6,
                rep=(i - 100) % 6,
                latent_loss=l,
                true_ARI=ga,
                base_true_ARI=b.base_true_ARI,
                harm=bool(l > 0.02 + 1e-12 or ga < b.base_true_ARI - 0.02),
            )
        p_deploy.append(pp)
        file_candidates = []
        for arm in ARMS:
            cand = read("B_candidates", i, arm)
            cand.insert(0, "file", i)
            cand.insert(1, "arm", arm)
            cand["support"] = (cand.H >= 0.5) & (cand.M > 0)
            cand["Q_gain"] = cand.q_upper < -old.v.eps(b.base_Q)
            cand["benefit"] = cand.geo | cand.gain | cand.Q_gain
            cand["relative_NI"] = cand.cluster & cand.support & cand.status.eq("NI")
            cand["relative_gain"] = cand.relative_NI & (cand.gain | cand.Q_gain)
            cand["reasons"] = [
                "; ".join(
                    tag
                    for tag, passed in [
                        ("C10", r.absolute),
                        ("форма " + str(r.failed), r.cluster),
                        ("устойчивость " + r.status, r.status == "NI"),
                        ("поддержка H/M", r.support),
                        ("геометрия или выигрыш", r.benefit),
                    ]
                    if not passed
                )
                or "допуск"
                for r in cand.itertuples()
            ]
            cand[["оставлены", "объединены", "исключены"]] = [
                explain(u, ids) for u in cand.s
            ]
            file_candidates.append(cand)
            labs[arm] = pd.read_csv(
                OUTPUT / arm / "B_labels" / f"{i:02}_adaptive.csv"
            ).label
        combined = pd.concat(file_candidates, ignore_index=True)
        if not real:
            ev, detail = assess(i, c, ids, p, z, combined, by, b)
            contrast += detail
            combined = combined.merge(
                ev, on=["s", "alg", "k"], how="left", validate="many_to_one"
            )
        candr.append(combined)
        labs["P"] = py + 1
        if real:
            labels.append(labs)
    results = pd.concat(
        [results, pd.DataFrame(p_deploy)], ignore_index=True
    ).sort_values(["file", "arm"])
    results["dataset"] = results.file.map(names)
    results["scenario"] = results.sc.map(dict(enumerate(SCENARIOS)))
    for col in ["оставлены", "объединены", "исключены"]:
        results[col] = ""
    for i in IDS:
        idx = results.file == i
        fs = load(i)[2]
        results.loc[idx, ["оставлены", "объединены", "исключены"]] = [
            explain(s, fs) for s in results.loc[idx, "s"]
        ]
    cands = pd.concat(candr, ignore_index=True)
    tables["Варианты 20"] = results[results.file < 100]
    tables["Синтетика 48"] = results[results.file >= 100]
    realrows = []
    for r in baseline.itertuples(index=False):
        i = r.ID
        b = results[(results.file == i) & (results.arm == "B0")].iloc[0]
        w = dict(
            ID=i,
            массив=names[i],
            УИК=b.n,
            позиций=b.d,
            исходная_размерность=b.d - 1,
            A_dim=r.A_dim,
            алгоритм=b.base_alg,
            k=b.base_k,
            Q95=b.base_Q,
            C10=b.base_C,
            **{
                "состав A": pd.read_csv(
                    real_dir(i) / f"A/{i:02}.csv", dtype={"s": str}
                ).s.iloc[0]
                if i > 12
                else pd.read_csv(
                    BASE / f"v11/results/historical/{i:02}.csv", dtype={"s": str}
                )
                .query("kind=='A'")
                .s.iloc[0]
            },
        )
        for arm in (*ARMS, "P"):
            z = results[(results.file == i) & (results.arm == arm)].iloc[0]
            w[arm + "_dim"] = z.dim
            w[arm + "_сокращение"] = z.reduced
        realrows.append(w)
    tables["Сводка 20"] = pd.DataFrame(realrows)
    tables["Кандидаты"] = cands
    tables["Скрытые различия"] = pd.DataFrame(contrast)
    tables["Чувствительность допуска"] = ablate(cands)
    tables["Точность P"] = ptab
    tables["Устойчивость операций"] = collect(OUTPUT / "panel_stability")
    tables["Взаимодействия"] = collect(OUTPUT / "effects")
    tables["Риск и прогноз"] = pd.read_csv(
        OUTPUT / "analysis" / "prediction.csv", dtype={"s": str}
    )
    tables["Корреляции"] = pd.read_csv(OUTPUT / "analysis" / "correlations.csv")
    tables["Сигнал позиций"] = pd.read_csv(OUTPUT / "analysis" / "signals.csv")
    tables["Точная проверка риска"] = pd.read_csv(
        OUTPUT / "analysis" / "exact_risk.csv"
    )
    tables["Время ранжирования"] = pd.read_csv(OUTPUT / "analysis" / "benchmark.csv")
    tables["Новые соседи"] = pd.concat(
        [read("neighbors", i, "L").assign(file=i) for i in IDS], ignore_index=True
    )
    tables["Повторы"] = collect(OUTPUT / "replays")
    rep = tables["Повторы"]
    if len(rep):
        data = []
        for (i, arm, model), g in rep.groupby(["file", "arm", "model"]):
            row = dict(
                file=i,
                arm=arm,
                model=model,
                n=len(g),
                mean_ARI=g.ARI.mean(),
                rate_reduced=g.reduced.mean(),
            )
            for col in ["same_s", "same_structure"]:
                ci = binomtest(int(g[col].sum()), len(g)).proportion_ci()
                row.update(
                    {col: g[col].mean(), col + "_lo": ci.low, col + "_hi": ci.high}
                )
            data.append(row)
        tables["Повторяемость"] = pd.DataFrame(data)
    tables["Метки 38733"] = pd.concat(labels, ignore_index=True)
    tests = []
    for arm in ["R", "L", "P", "mean", "variance"]:
        for population in ("реальные", "синтетика"):
            g = results[results.file.lt(100) == (population == "реальные")]
            x = g[g.arm == arm].set_index("file")
            b = g[g.arm == "B0"].set_index("file")
            for safe in [False, True] if population == "синтетика" else [False]:
                xx = x.reduced & (~trues(x.harm) if safe else True)
                bb = b.reduced & (~trues(b.harm) if safe else True)
                w = int((xx & ~bb).sum())
                l = int((~xx & bb).sum())
                tests.append(
                    dict(
                        arm=arm,
                        pop=population,
                        safe=safe,
                        files=len(x),
                        accepted=xx.sum(),
                        baseline=bb.sum(),
                        wins=w,
                        losses=l,
                        harms=trues(x.harm).sum()
                        if population == "синтетика"
                        else np.nan,
                        p=binomtest(w, w + l, 0.5, alternative="greater").pvalue
                        if w + l
                        else 1.0,
                    )
                )
    tt = pd.DataFrame(tests)
    tt["p_Holm"] = np.nan
    for (_, safe), g in tt[tt.arm.isin(["R", "L"])].groupby(["pop", "safe"]):
        ix = list(g.sort_values("p").index)
        v = min(1.0, 2 * tt.at[ix[0], "p"])
        tt.loc[ix, "p_Holm"] = [v, max(v, tt.at[ix[1], "p"])]
    tables["Парные сравнения"] = tt
    archive = pd.read_csv(BASE / "v13/tables/Отказы 12.csv", dtype={"s": str})
    tables["Архив 106"] = archive
    TABS.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(TABS / (name + ".csv"), index=False, encoding="utf-8-sig")
    return tables
