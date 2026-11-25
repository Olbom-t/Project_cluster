"""Ablation of coverage and full-data trade-offs on the frozen resolution grid."""

from experiments import *


def assess(key):
    _, c, _ = data(key)
    p = stage_a.shares(c)
    F = dist(p)
    o = ordered(p)
    rows = []
    ys = []
    for (alg, k), (y, _) in v.fit_grid(F, KS):
        ys.append(y)
        rows.append(dict(alg=alg, k=k, **compact(geometry(o, y, k))))
    for j, m in enumerate(v.MODELS):
        series = []
        for i in range(8):
            q = stage_a.shares(stage_a.draw(c, 73201100 + j * 100000 + i, m))
            series.append(
                [
                    overlap(y, z)[0]
                    for y, (_, (z, _)) in zip(ys, v.fit_grid(dist(q), KS))
                ]
            )
        series = np.array(series)
        for l, r in enumerate(rows):
            r["HM"[j]] = series[:, l].mean()
            r["SE_" + "HM"[j]] = series[:, l].std(ddof=1) / np.sqrt(8)
    # Choose by the published panel rule, plus a paired two-criterion ablation.
    tr = Trial(c)
    gr = tr.stage(tr.bits)
    three = select_grid(gr)
    arr = np.array([[r["q"], -min(r["H"], r["M"])] for r in gr])
    ranks = np.stack([1 + (arr < a - [0.01, 0.02] - 1e-12).sum(0) for a in arr])
    two = min(
        zip(gr, ranks),
        key=lambda it: (max(it[1]), sum(it[1]), it[0]["k"], it[0]["q"], it[0]["alg"]),
    )[0]
    for r in rows:
        r["primary"] = (r["alg"], r["k"]) == (three["alg"], three["k"])
        r["omit_C10"] = (r["alg"], r["k"]) == (two["alg"], two["k"])
        r["stable"] = min(r["H"], r["M"])
    bestC = min(rows, key=lambda r: (-r["c10"], r["q"], -r["stable"], r["k"]))
    bestS = min(rows, key=lambda r: (-r["stable"], -r["c10"], r["q"], r["k"]))
    for r in rows:
        r["max_C10"] = r is bestC
        r["max_S"] = r is bestS
        r["frontier"] = not any(
            o["c10"] >= r["c10"]
            and o["q"] <= r["q"]
            and o["stable"] >= r["stable"]
            and (o["c10"] > r["c10"] or o["q"] < r["q"] or o["stable"] > r["stable"])
            for o in rows
        )
    save(rows, OUT / "coverage", key)
    print("coverage", key, flush=True)


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:]:
        assess(key)
