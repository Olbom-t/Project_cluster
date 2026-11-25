"""Increase confirmation samples for candidates surviving the whole-file geometry tests."""

from experiments import *


def assess(key, c, proposals, budget):
    if not proposals:
        return [dict(key=key, status="none_after_geometry")]
    tr = Trial(c)
    base = select_grid(tr.stage(tr.bits))
    keys = {rowkey(base)} | {rowkey(r) for r in proposals}
    # Same validation panel and first twelve draws as the selection procedure.
    perm = np.random.default_rng(104971).permutation(len(c))
    cc = c[np.sort(perm[-min(256, len(c)) :])]
    p = stage_a.shares(cc)
    ys = {k: fit(dist(project(p, k[0])), k[1:])[0] for k in keys}
    scores = {k: np.empty((2, 96, 2)) for k in keys}
    for h, m in enumerate(v.MODELS):
        for i in range(96):
            x = stage_a.shares(stage_a.draw(cc, tr.seed + 700000 + 50000 * h + i, m))
            for k in keys:
                z = fit(dist(project(x, k[0])), k[1:])[0]
                ar, pe, _ = overlap(ys[k], z)
                scores[k][h, i] = ar, np.nan_to_num(pe).mean()
    out = []
    for r in proposals:
        ds = scores[rowkey(r)] - scores[rowkey(base)]
        for reps in (12, 32, 96):
            g = ds[:, :reps]
            mean = g.mean(1)
            sd = g.std(1, ddof=1) / np.sqrt(reps)
            crit = t.ppf(1 - 0.05 / (3 * budget), reps - 1)
            lower = mean - crit * sd
            upper = mean + crit * sd
            out.append(
                dict(
                    key=key,
                    status="checked",
                    mode=r["mode"],
                    **record(r, tr.d),
                    R=reps,
                    pass_ni=lower.min() >= -0.02 - 1e-12,
                    harm_supported=upper.min() < -0.02 - 1e-12,
                    inconclusive=lower.min() < -0.02 - 1e-12 <= upper.min(),
                    lo_ari_H=lower[0, 0],
                    lo_ari_M=lower[1, 0],
                    lo_peer_H=lower[0, 1],
                    lo_peer_M=lower[1, 1],
                    mean_ari_H=mean[0, 0],
                    mean_ari_M=mean[1, 0],
                )
            )
    return out


def run(k):
    if k.startswith("S"):
        sc, i = map(int, k[1:].split("_"))
        c = synth(sc, i)[0]
        f = OUT / "synthetic_known" / f"{sc}_{i}.csv"
        if not f.exists():
            return False
        g = pd.read_csv(f, dtype={"spec": str})
        # For this external audit the known composition is the sole hypothesis per mode.
        budget = 2
    else:
        c = data(k)[1]
        g = pd.read_csv(OUT / "real" / k / "gates.csv", dtype={"spec": str})
        budget = (
            2
            * c.shape[1]
            * (g.loc[~g.local, "spec"].nunique() + c.shape[1] * (c.shape[1] - 1) // 2)
        )
    proposals = [
        dict(s=spec(r.spec), k=int(r.k), alg=r.alg, mode=r.mode)
        for r in g[g.relative_geometry].itertuples()
    ]
    save(assess(k, c, proposals, budget), OUT / "confirmation_precision", k)
    return True


if __name__ == "__main__":
    import sys

    for k in sys.argv[1:]:
        if not run(k):
            raise ValueError("Missing independent case " + k)
