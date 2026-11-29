"""Diagnostic retention of repeatedly observed full-profile edges. No nomination."""

from graph import *


def diagnose(i):
    f, c, names, _, _ = dataset(i)
    c, order = old.canonical(c, names)
    a = c[old.panel(len(c), 144)]
    ats = old.atom(a.shape[1])
    n = len(a)
    ii = np.arange(n)[:, None]
    base = pack(a, ats)
    series = []
    for h, m in enumerate(("hyper", "multi")):
        series.append(
            [pack(old.draw(a, 96000000 + 100 * h + j, m), ats)[2] for j in range(4)]
        )
    path = HERE / "results/control" / f"{i}.csv"
    controls = pd.read_csv(path, dtype={"s": str}).query("mode=='adaptive'")
    out = []
    for arm, s in controls[["arm", "s"]].itertuples(index=False, name=None):
        g = pack(a, old.backmap(old.spec(s), order))[2]
        for h in scales(n):
            b = base[1][:, :h]
            persistent = np.logical_and.reduce(
                [sum(R[ii, b] <= h for R in model) >= 3 for model in series]
            )
            kept = g[ii, b] <= h
            for tag, pool in [("устойчивые", persistent), ("остальные", ~persistent)]:
                sizes = pool.sum(1)
                valid = sizes > 0
                recall = (pool & kept).sum(1)[valid] / sizes[valid]
                out.append(
                    dict(
                        file=i,
                        arm=arm,
                        s=s,
                        h=h,
                        edges=tag,
                        count=int(pool.sum()),
                        anchors=valid.sum(),
                        coverage=valid.mean(),
                        share=pool.mean(),
                        recall=recall.mean() if len(recall) else np.nan,
                        loss_q95=np.quantile(1 - recall, 0.95)
                        if len(recall)
                        else np.nan,
                    )
                )
    return out
