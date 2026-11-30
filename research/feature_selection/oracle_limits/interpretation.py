from extras import *


def enrich(tabs):
    g = tabs["Реальный банк"].merge(
        tabs["Пилот устойчивости"][["file", "s", "min_delta"]],
        on=["file", "s"],
        validate="one_to_one",
    )
    rows = []
    fronts = []
    for i, v in g.groupby("file"):
        _, c, names, _, _ = load(i)
        lead = tabs["Реальные 20"].query("file==@i")
        for r in lead.itertuples():
            s = old.spec(r.selected)
            missing = ((1 << len(names)) - 1) ^ sum(s)
            desc = lambda b: " + ".join(n for j, n in enumerate(names) if b >> j & 1)
            rows.append(
                dict(
                    file=i,
                    nomination=r.nomination,
                    s=r.selected,
                    retained=" | ".join(desc(b) for b in s if b.bit_count() == 1),
                    joined=" | ".join(desc(b) for b in s if b.bit_count() > 1),
                    omitted=desc(missing),
                )
            )
        # Frontier for candidates meeting the empirical relative form. Budget, confirmation and absolute C10 remain separate.
        p = v[v.viol == 0].copy()
        values = np.array(p[["Q", "dim", "min_delta"]], float)
        values[:, 2] *= -1
        for idx, r in enumerate(p.itertuples()):
            dominated = (
                (values <= values[idx]).all(1) & (values < values[idx]).any(1)
            ).any()
            if not dominated:
                fronts.append(
                    dict(
                        file=i,
                        s=r.s,
                        dim=r.dim,
                        Q=r.Q,
                        C10=r.C10,
                        maxloss=r.maxloss,
                        sil=r.sil,
                        min_delta_panel=r.min_delta,
                        full=r.full,
                    )
                )
    tabs["Реальные составы"] = pd.DataFrame(rows)
    tabs["Достижимые компромиссы"] = pd.DataFrame(fronts)
    q = tabs["Решения Б"].query("mode=='adaptive'").copy()
    loss = []
    for (sc, j), v in q.groupby(["sc", "rep"]):
        c, p, z, info = generate(sc, j, 1)
        D = pdist(p, "cityblock") / 2
        for r in v.itertuples():
            s = old.spec(r.s)
            proj = np.column_stack(
                [p[:, [k for k in range(c.shape[1]) if b >> k & 1]].sum(1) for b in s]
            )
            ll = (D - pdist(proj, "cityblock") / 2).max()
            loss.append(
                dict(
                    sc=sc,
                    rep=j,
                    arm=r.arm,
                    accepted=r.reduced,
                    s=r.s,
                    delta_ARI=r.truth - r.base_truth,
                    max_latent_loss=ll,
                    lost_geometry=ll > 0.02 + 1e-12,
                    improved_type=bool(z is not None and r.truth > r.base_truth + 0.02),
                )
            )
    tabs["Потери при допуске"] = pd.DataFrame(loss)
    return tabs
