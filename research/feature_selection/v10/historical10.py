"""Whole-file paired checks of the locked 9.0-D hypotheses under both baselines."""

from experiments import *
from selection9 import geometry as previous_geometry


def verify(key):
    _, c, _ = data(key)
    tr = Trial(c)
    base, w, _, _ = tr.run()
    prior = pd.read_csv(OLD / "results" / "closure.csv", dtype={"key": str, "s": str})
    prior = prior[(prior.key == key) & prior.cluster_pass]
    oldbase = dict(
        s=tr.bits, alg=prior.iloc[0].base_algorithm, k=int(prior.iloc[0].base_k)
    )
    pairs = []
    for r in prior.itertuples():
        s = spec(r.s)
        for design, cand, full in [
            ("legacy", dict(s=s, alg=r.algorithm, k=r.k), oldbase),
            ("matched_new", dict(s=s, alg=base["alg"], k=base["k"]), base),
            ("adaptive_new", select_grid(tr.stage(s)), base),
        ]:
            pairs.append((design, cand, full))
    rows = []
    profiles = []
    refs = {rowkey(r): r for _, c, b in pairs for r in (c, b)}
    F = dist(tr.p)
    folds = np.random.default_rng(62004).permutation(len(c)) % 8
    for k, r in refs.items():
        orig = tr.full(r)
        a, md = fit(dist(project(tr.p, k[0])), k[1:])
        pv, _ = previous_geometry(F, a, md, 0.10, folds)
        profiles.append(
            dict(
                **record(r, tr.d),
                q=orig["q"],
                c10=orig["c10"],
                c5=orig["c5"],
                c15=orig["c15"],
                c20=orig["c20"],
                own=pv[1],
                silhouette=-pv[2],
                largest=orig["bigq"],
                worst=orig["worst"],
                loss=projected_loss(*tr.wo[:3], project(tr.p, k[0])),
            )
        )
    for j, m in enumerate(v.MODELS):
        for i in range(32):
            x = stage_a.shares(stage_a.draw(c, 61119000 + j * 100000 + i, m))
            vals = {}
            for k, r in refs.items():
                z = tr.full(r)["y"]
                y = fit(dist(project(x, k[0])), k[1:])[0]
                ar, pe, gr = overlap(z, y)
                aligned, _ = v.old.align(z, y)
                vals[k] = np.array([ar, np.nan_to_num(pe).mean(), aligned.mean()])
            for design, cand, full in pairs:
                ca = vals[rowkey(cand)]
                fu = vals[rowkey(full)]
                rows.append(
                    dict(
                        design=design,
                        model=m,
                        rep=i,
                        **record(cand, tr.d),
                        base_alg=full["alg"],
                        base_k=full["k"],
                        ari=ca[0],
                        base_ari=fu[0],
                        delta_ari=ca[0] - fu[0],
                        delta_peer=ca[1] - fu[1],
                        delta_aligned=ca[2] - fu[2],
                    )
                )
    save(rows, OUT / "legacy" / key, "paired")
    save(profiles, OUT / "legacy" / key, "profiles")
    print("legacy", key, flush=True)


if __name__ == "__main__":
    import sys

    for key in sys.argv[1:]:
        verify(key)
