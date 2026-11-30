from summarize import *
from graph import graph_matrix


def followups():
    tabs = []
    for o in range(10, 34):
        q = collect((ROOT / f"auto/{o}").glob("*/choices.csv"))
        for r in q.query("mode=='adaptive' and arm!='full'").itertuples():
            orig = (
                csv(ROOT / f"auto/-1/{r.sc * 100 + r.rep:04}/choices.csv")
                .query("mode=='adaptive' and arm=='B0'")
                .iloc[0]
            )
            tabs.append(
                dict(
                    sc=r.sc,
                    rep=r.rep,
                    arm=r.arm,
                    model="H" if o < 22 else "M",
                    repeat=o,
                    s=r.s,
                    same_s=r.s == orig.s,
                    same_nom=set(r.nom.split("|")) == set(orig.nom.split("|")),
                    reduced=r.reduced,
                    delta_ARI=r.truth - r.base_truth,
                )
            )
    return pd.DataFrame(tabs)


def paired_comparison(nom):
    baseline = nom[nom.arm == "B0"].set_index(["sc", "rep"])
    rows = []
    for arm, g in nom.groupby("arm"):
        df = g.set_index(["sc", "rep"])
        for col in ["nom_gain", "final_gain"]:
            delta = df[col] - baseline[col]
            w = int((delta > 0.02).sum())
            l = int((delta < -0.02).sum())
            rows.append(
                dict(
                    arm=arm,
                    stage=col,
                    files=len(df),
                    wins=w,
                    losses=l,
                    within_margin=len(df) - w - l,
                    median=delta.median(),
                    mean=delta.mean(),
                    p_exploratory=binomtest(w, w + l, 0.5).pvalue if w + l else 1.0,
                )
            )
    return pd.DataFrame(rows)


def benchmark(choices):
    out = []
    for sc in range(len(SC)):
        raw, _, _, _ = generate(sc, 0, 1)
        c, order = old.canonical(raw, [f"x{k + 1}" for k in range(raw.shape[1])])
        p = c / c.sum(1, keepdims=True)
        tt = choices.query("sc==@sc and rep==0 and mode=='adaptive'").set_index("arm")
        for name in ["mean", "variance", "laplacian"]:
            times = []
            for _ in range(7):
                st = time.perf_counter()
                if name == "mean":
                    val = p.mean(0)
                elif name == "variance":
                    val = p.var(0)
                else:
                    O = fast(c, old.atom(c.shape[1]), 10)
                    W = graph_matrix(O, 10)
                    deg = np.asarray(W.sum(1)).ravel()
                    xc = p - np.average(p, axis=0, weights=deg)
                    den = (deg[:, None] * xc**2).sum(0)
                    val = -np.divide(
                        (xc * (deg[:, None] * xc - W @ xc)).sum(0),
                        den,
                        out=np.ones(len(den)),
                        where=den > 0,
                    )
                x, y = np.argsort(val, kind="stable")[:2]
                x, y = 1 << int(x), 1 << int(y)
                s = tuple(sorted(set(old.atom(c.shape[1])) - {x, y} | {x + y}))
                times.append(time.perf_counter() - st)
            assert ext(s, order) == tt.loc[name, "nom"]
            out.append(
                dict(
                    sc=sc,
                    arm=name,
                    seconds=np.median(times),
                    scope="ранг; подготовлены исходные доли",
                )
            )
        for name in ["risk", "B0", "A", "LG1"]:
            out.append(
                dict(
                    sc=sc,
                    arm=name,
                    seconds=tt.loc[name, "nom_seconds"],
                    scope="замер исходного запуска; общий банк вынесен",
                )
            )
    return pd.DataFrame(out)
