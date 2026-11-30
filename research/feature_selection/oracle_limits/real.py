from automatic import *
from scipy.stats import t

BASE = ROOT.parent
LG = BASE / "local_graph"
FS = BASE / "v12_feature_trials"


def csv(p):
    return pd.read_csv(p, dtype={"s": str})


def real_one(i):
    dest = ROOT / "real" / f"{i:02}"
    if (dest / "paired.csv").exists():
        return i
    f, raw, ids, _, _ = load(i)
    c, order = old.canonical(raw, ids)
    n, d = c.shape
    atom = old.atom(d)
    source = csv(LG / "tables/Сводка.csv").set_index("file").loc[i]
    bk = (source.alg, int(source.k))
    lg = csv(LG / "tables/Проверка кандидатов Б.csv")
    fs = csv(FS / "tables/Кандидаты.csv")
    candidate = (
        fs[fs.file == i].s.tolist()
        + lg[lg.file == i].s.tolist()
        + csv(LG / f"results/control/{i}.csv").s.tolist()
    )
    bank = (
        all_masks(d).copy()
        if d <= 5
        else {old.backmap(old.spec(s), order) for s in candidate} | set(extra(c))
    )
    bank = {s for s in bank if 0 < old.coords(s, d) < d - 1}
    F = old.exact_matrix(c, atom)
    ordF = old.order_matrix(F)
    by = old.fit(F, bk)[0]
    archive = csv(LG / f"results/native/labels/{i}.csv")
    assert np.array_equal(by + 1, archive.full) and np.array_equal(
        f.source_line, archive.source_line
    )
    write(dest / "labels.csv", f[["source_line", "uik"]].assign(label=by + 1))
    records = []
    for s in [atom, *sorted(bank)]:
        D = F if s == atom else old.exact_matrix(c, s)
        y = by if s == atom else old.fit(D, bk)[0]
        g = old.geometry(ordF, y, bk[1], True)
        if s == atom:
            base = g
        upper = (
            g["q"]
            - base["q"]
            + t.ppf(0.95, 7) * np.sqrt(7) * (g["jq"] - base["jq"]).std()
        )
        sil = old.silhouette(F, y, bk[1])
        if s == atom:
            bs = sil
        checks = [
            upper <= old.v.eps(base["q"]),
            g["c10"] >= base["c10"] - 0.02,
            sil >= bs - 0.02,
            g["bigq"] <= base["bigq"] + old.v.eps(base["bigq"]),
            g["worst"] <= base["worst"] + old.v.eps(base["worst"]),
        ]
        loss = 0 if s == atom else np.subtract(F, D, out=D).max()
        records.append(
            dict(
                file=i,
                n=n,
                d=d,
                full=s == atom,
                s=ext(s, order),
                dim=old.coords(s, d),
                alg=bk[0],
                k=bk[1],
                Q=g["q"],
                C5=g["c5"],
                C10=g["c10"],
                C15=g["c15"],
                C20=g["c20"],
                bigQ=g["bigq"],
                worst=g["worst"],
                sil=sil,
                maxloss=loss,
                ARI_base=old.overlap(by, y)[0],
                q_upper=upper,
                viol=5 - sum(checks),
                absolute=g["c10"] >= 0.9,
            )
        )
    tab = pd.DataFrame(records)
    write(dest / "grid.csv", tab)
    del F, ordF
    lead = (
        tab[~tab.full]
        .sort_values(
            ["viol", "absolute", "q_upper", "maxloss", "dim", "s"],
            ascending=[True, False, True, True, True, True],
        )
        .iloc[0]
    )
    s = old.backmap(old.spec(lead.s), order)
    cy = old.fit(old.exact_matrix(c, s), bk)[0]
    vals = []
    for h, m in enumerate(("hyper", "multi")):
        for j in range(32):
            x = old.draw(c, 43000000 + 2500 * i + 1000 * h + j, m)
            for tag, ms, y in [("base", atom, by), ("candidate", s, cy)]:
                yy = old.fit(old.exact_matrix(x, ms), bk)[0]
                ar, peer, _ = old.overlap(y, yy)
                vals.append(
                    dict(
                        file=i,
                        s=lead.s,
                        role=tag,
                        model=m,
                        rep=j,
                        ARI=ar,
                        J=np.nan_to_num(peer).mean(),
                    )
                )
    write(dest / "paired.csv", vals)
    return i


if __name__ == "__main__":
    runjobs(real_one, [(i,) for i in range(1, 21)])
