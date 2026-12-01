"""Verify frozen reference data and the empirical margin identity independently."""

from experiment import OUT, FILES, IDS, data, old, pd, np, HERE, AREA, real_dir
from margin_rule import margins
from itertools import combinations
from publish_cm import read


def main():
    ga = read(AREA / "exhaustive_a/comparison.csv").set_index("id")
    reps = read(HERE / "tables/Внешние повторы.csv")
    totals = 0
    for i in FILES:
        native = read(OUT / str(i) / "native.csv")
        base = native[native.method == "full"].iloc[0]
        if i in IDS:
            totals += int(base.n)
            r = ga.loc[i]
            assert (
                r.TV == 0
                and base.k == r.k
                and np.allclose(
                    [base.q, base.c10, base.sil], [r.q, r.c10, r.sil], atol=1e-12
                )
            )
            for x in reps[reps.id == i].itertuples():
                rr = (
                    read(real_dir(i) / f"outer/{i:02}_{x.model}_{x.rep:02}.csv")
                    .query("mode=='joint'")
                    .iloc[0]
                )
                assert np.allclose(
                    [x.base_ARI, x.base_J], [rr.ari, rr.peer], atol=2e-12
                )
            continue
        _, c, _, truth = data(i)
        F = old.exact_matrix(c, old.atom(c.shape[1]))
        y = read(OUT / str(i) / "labels.csv").full.to_numpy() - 1
        for s in [old.atom(4), (2,), (1, 2, 12)]:
            W = old.exact_matrix(c, s)
            full_margin = margins(F, y)
            reduced = margins(W, y)
            for a, g in enumerate(y):
                own = (y == g) & (np.arange(len(y)) != a)
                gaps = []
                loss = F[a] - W[a]
                for h in np.unique(y):
                    if h == g:
                        continue
                    other = y == h
                    gap = F[a, other].mean() - F[a, own].mean()
                    gaps.append(gap - (loss[other].mean() - loss[own].mean()))
                assert abs(min(gaps) - reduced[a]) < 1e-11
        if i == 102:
            screen = read(OUT / str(i) / "screen.csv").query("depth==1 and dim<3")
            assert len(screen) == 12 and (screen.collisions > 0).all()
    assert totals == 20953
    print(
        "OK: 10 archived baselines, archive-matched outer draws, both controls, margin identity, negative-control witnesses."
    )


if __name__ == "__main__":
    main()
