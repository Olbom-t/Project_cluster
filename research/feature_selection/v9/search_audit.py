"""Targeted miss audit, conditional ablations and a weighted full-dimensional comparator."""

from pilot import tables
from search import (
    MODELS,
    ROOT,
    atom,
    coords,
    dist,
    fit,
    merged,
    name,
    np,
    overlap,
    pd,
    project,
    screen,
    seed,
    stage_a,
    v,
)
from selection9 import quick
import itertools, sys


def audit(key):
    folder = ROOT / "results" / key
    _, c, p, names = v.read_data(tables, key)
    d = p.shape[1]
    hist = pd.read_csv(folder / "metrics.csv", dtype={"s": str})
    base = hist[hist.s == name(atom(d))].iloc[0]
    ident = (base.alg, int(base.k))
    bits = atom(d)
    tr = v.panels(len(c))[0]
    if len(tr) > 144:
        tr = np.sort(np.random.default_rng(71838).choice(tr, 144, replace=False))
    a = c[tr]
    x = stage_a.shares(a)
    F = dist(x)
    from method import selection

    anchor = selection(c, base=441000, grid=[3, 5, 8, 12], reps=8)
    known, _, universe = screen(a, anchor)
    N = len(x)
    ref, md = fit(F, ident)
    Q = quick(F, ref, md)
    noises = [
        stage_a.shares(stage_a.draw(a, seed(445000, m, r), m))
        for m in MODELS
        for r in range(3)
    ]
    records = []
    cache = {}

    def score(s):
        if s not in cache:
            yy, mm = fit(dist(project(x, s)), ident)
            q = quick(F, yy, mm)
            per = []
            for z in noises:
                per.append(overlap(yy, fit(dist(project(z, s)), ident)[0])[0])
            cache[s] = [q, np.mean(per[:3]), np.mean(per[3:])]
        return cache[s]

    rng = np.random.default_rng(813300)
    res = []
    for m in range(1, d - 1):
        eligible = [s for s in universe if coords(s, d) == m]
        zz = known[known.dim == m]
        short = set(zz.loc[zz.short, "s"])
        other = [s for s in eligible if s not in short]
        sample = [
            other[i] for i in rng.choice(len(other), min(16, len(other)), replace=False)
        ]
        paths = {s: set() for s in short | set(zz.s) | set(sample)}
        for s in short:
            paths[s].add("short")
        for s in sample:
            paths[s].add("random_omitted")
        for r in zz.itertuples():
            if r.path:
                paths[r.s].update(r.path.split(","))
            if r.on_front:
                paths[r.s].add("Pareto")
        for s, how in paths.items():
            q, H, M = score(s)
            res.append(
                dict(
                    key=key,
                    dim=m,
                    s=name(s),
                    strategy=",".join(sorted(how)),
                    Q95=q,
                    H=H,
                    M=M,
                    S=min(H, M),
                    loss=universe[s][0],
                )
            )
    pd.DataFrame(res).to_csv(folder / "strategies.csv", index=False)
    # Two-way departure from additive effects on the same tuning precincts and the same six draws.
    q0, h0, m0 = score(bits)
    for j, l in itertools.combinations(range(d), 2):
        j1 = score(tuple(b for b in bits if b != bits[j]))
        l1 = score(tuple(b for b in bits if b != bits[l]))
        both = score(tuple(b for b in bits if b not in (bits[j], bits[l])))
        pool = score(merged(bits, bits[j], bits[l]))
        interaction = np.array(both) - j1 - np.array(l1) + [q0, h0, m0]
        records.append(
            dict(
                key=key,
                j=j + 1,
                l=l + 1,
                interaction_Q=interaction[0],
                interaction_H=interaction[1],
                interaction_M=interaction[2],
                pool_Q=pool[0] - q0,
                pool_H=pool[1] - h0,
                pool_M=pool[2] - m0,
            )
        )
    pd.DataFrame(records).to_csv(folder / "joint.csv", index=False)
    W = v.old.reliability_weights(x, a.sum(1))
    rows = []
    FF = dist(p)
    for weighted in [False, True]:
        ww = W if weighted else np.ones(d)
        yy, mm = fit(dist(p * ww), ident)
        q, g, *_ = v.old.quality(FF, yy, mm)
        vals = {}
        for m in MODELS:
            run = []
            for r in range(6):
                pp = stage_a.shares(stage_a.draw(c, seed(37000000, m, r), m))
                zz, _ = fit(dist(pp * ww), ident)
                run.append(overlap(yy, zz)[0])
            vals[m] = np.mean(run)
        rows.append(
            dict(
                key=key,
                weighted=weighted,
                k=ident[1],
                dim=d - 1,
                weight_min=ww.min(),
                weight_max=ww.max(),
                q95=q["q95"],
                sil=q["sil"],
                **vals,
            )
        )
    pd.DataFrame(rows).to_csv(folder / "weight.csv", index=False)


if __name__ == "__main__":
    for key in sys.argv[1:]:
        audit(key)
        print(key, flush=True)
