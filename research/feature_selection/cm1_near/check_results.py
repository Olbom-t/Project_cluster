"""Audit cardinalities, native evidence, sampled settings, and simple baselines."""

from near_search import HERE, AREA, IDS, D, GRID, Draw, read, old, np, pd, ext, groups
from screening import exact_guard


def check(i):
    path = HERE / "results" / str(i) / "native"
    allrows = read(path / "final.csv")
    assert allrows["mask"].is_unique
    t = allrows[allrows.dim == 12]
    assert t.family.value_counts().to_dict() == dict(mixed=1092, merge=91, omit2=91)
    assert t.pair_gate.isin(["pass", "fail"]).all()
    assert not t[t.family != "mixed"].status.eq("open").any()
    assert (
        t[t.pair_gate == "fail"].status.isin(["pair", "pair_full", "adaptive"])
    ).all()
    archive = read(AREA / "cm1_search/results/native_fits.csv").query("id==@i")
    ar = set(archive["mask"]) & set(t["mask"])
    assert not set(t.loc[t.status == "open", "mask"]) & ar
    proofs = pd.concat(
        [read(path / "proofs.csv"), read(path / "more_proofs.csv")], ignore_index=True
    )
    assert set(proofs["mask"]) == set(
        allrows.loc[allrows.status == "all_settings", "mask"]
    )
    assert not proofs.duplicated(["mask", "alg", "k"]).any()
    assert (proofs.groupby("mask").size() == 2 * len(GRID)).all()
    assert set(zip(proofs.alg, proofs.k)) == {
        (a, k) for a in ("medoids", "hierarchy") for k in GRID
    }
    dr = Draw(i, "native")
    x = dr.c[:, np.argsort(dr.order)]
    totals = x.sum(1)
    core = np.flatnonzero(dr.core_margin > 0.02 + 1e-12)
    full = dr.F[np.ix_(core, core)]
    lines = dr.f.source_line.to_numpy()
    idx = dict(zip(lines, range(len(lines))))
    # Verify all reported pair witnesses against the independent integer expression.
    for r in allrows.dropna(subset=["line_i", "line_j"]).itertuples():
        a, b = idx[r.line_i], idx[r.line_j]
        assert (
            a in core and b in core and dr.y[a] != dr.y[b] and dr.F[a, b] > 0.10 + 1e-12
        )
        z = x[a] * totals[b] - x[b] * totals[a]
        numerator = sum(
            abs(sum(z[j] for j in range(D) if h >> j & 1)) for h in groups(r.mask)
        )
        assert 25 * numerator <= totals[a] * totals[b]
    # A full pair test across all core rows confirms one passing mask per family.
    for fam, sub in t[t.pair_gate == "pass"].groupby("family"):
        mask = sub.iloc[0]["mask"]
        keep = old.counts(x[core], groups(mask))
        assert exact_guard(x[core], totals[core], dr.y[core], full, keep) == (-1, -1)
    # Independent row-by-row verification of both trees of settings for one mask.
    # Cover every kind of rejection used on this file, in addition to the complete grid.
    samples = proofs.groupby("reason")["mask"].first().unique()
    for mask in samples:
        chosen = proofs[proofs["mask"] == mask].set_index(["alg", "k"])
        W = old.exact_matrix(dr.c, dr.local(mask))
        for cfg, (z, _) in old.v.fit_grid(W, GRID):
            rr = chosen.loc[cfg]
            if rr.reason in (3, 4):
                members = np.flatnonzero(z == int(rr.group))
                u, v = np.triu_indices(len(members), 1)
                vals = dr.F[members[u], members[v]]
                assert (
                    len(vals) == rr.pairs_total
                    and np.sum(vals > rr.limit) >= rr.pairs_above
                )
                k = "bigq" if rr.reason == 3 else "worst"
                if rr.reason == 3:
                    assert int(rr.group) == np.argmax(np.bincount(z))
                assert np.isclose(
                    rr.limit, dr.geometry[1][k] + old.v.eps(dr.geometry[1][k]) + 1e-12
                )
                assert np.quantile(vals, 0.95) > rr.limit
                continue
            a = idx[rr.line]
            m = ext.margins(dr.F, z)[a]
            assert np.isclose(m, rr.margin)
            if rr.reason == 5:
                b = ext.margins(W, z)[a]
                wrong = (
                    (dr.core_margin[a] > 0.02 + 1e-12 and min(m, b) <= 1e-12)
                    or (m > 0.02 + 1e-12 and b <= 1e-12)
                    or (b > 0.02 + 1e-12 and m <= 1e-12)
                )
                assert wrong
                n, restored = ext.assignments(dr.F, W, dr.y, z, dr.core_margin)
                assert n > len(restored) and a not in restored
                continue
            assert dr.core_margin[a] > 0.02 + 1e-12 and m <= 1e-12
            own = np.flatnonzero(z == z[a])
            own = own[own != a]
            prev = np.flatnonzero(dr.y == dr.y[a])
            prev = prev[prev != a]
            assert (
                m <= -0.02 + 1e-12
                or len(own) < 2
                or np.quantile(dr.F[a, own], 0.9)
                > np.quantile(dr.F[a, prev], 0.9) - 0.01 + 1e-12
            )
            if cfg == ("hierarchy", 32):
                wrong, restored = ext.assignments(dr.F, W, dr.y, z, dr.core_margin)
                assert wrong > len(restored) and a not in restored
    print(i, len(t), len(proofs), "OK", flush=True)


if __name__ == "__main__":
    import sys

    for i in list(map(int, sys.argv[1:])) or IDS:
        check(i)
