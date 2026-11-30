from real import *


def check_stability(i):
    dest = ROOT / "real" / f"{i:02}"
    target = dest / "stability_check.csv"
    if target.exists():
        return i
    g = csv(dest / "grid.csv")
    f, raw, ids, _, _ = load(i)
    c, order = old.canonical(raw, ids)
    n, d = c.shape
    ix = old.panel(n, 256)
    a = c[ix]
    ref = g[g.full].iloc[0]
    bk = (ref.alg, int(ref.k))
    xs = [
        old.draw(a, 83000000 + i * 2500 + m * 1000 + j, model)
        for m, model in enumerate(("hyper", "multi"))
        for j in range(4)
    ]
    pilot = []
    for r in g.itertuples():
        s = old.backmap(old.spec(r.s), order)
        y = old.fit(old.exact_matrix(a, s), bk)[0]
        dif = []
        for x in xs:
            yy = old.fit(old.exact_matrix(x, s), bk)[0]
            ar, peer, _ = old.overlap(y, yy)
            dif.append([ar, np.nan_to_num(peer).mean()])
        v = np.array(dif).reshape(2, 4, 2).mean(1)
        if r.full:
            base = v
        pilot.append(
            dict(
                file=i,
                s=r.s,
                full=r.full,
                viol=r.viol,
                H=v[0, 0],
                M=v[1, 0],
                min_delta=(v - base).min(),
                absolute=r.absolute,
            )
        )
    pilot = pd.DataFrame(pilot)
    write(dest / "pilot_stability.csv", pilot)
    lead = (
        pilot[~pilot.full]
        .sort_values(["viol", "min_delta", "s"], ascending=[True, False, True])
        .iloc[0]
    )
    previous = csv(dest / "paired.csv")
    if lead.s == previous.iloc[0].s:
        write(target, previous)
        return i
    rows = previous[previous.role == "base"].assign(s=lead.s).to_dict("records")
    s = old.backmap(old.spec(lead.s), order)
    y = old.fit(old.exact_matrix(c, s), bk)[0]
    for h, m in enumerate(("hyper", "multi")):
        for j in range(32):
            x = old.draw(c, 43000000 + 2500 * i + 1000 * h + j, m)
            yy = old.fit(old.exact_matrix(x, s), bk)[0]
            ar, peer, _ = old.overlap(y, yy)
            rows.append(
                dict(
                    file=i,
                    s=lead.s,
                    role="candidate",
                    model=m,
                    rep=j,
                    ARI=ar,
                    J=np.nan_to_num(peer).mean(),
                )
            )
    write(target, rows)
    return i


if __name__ == "__main__":
    runjobs(check_stability, [(i,) for i in range(1, 21)])
