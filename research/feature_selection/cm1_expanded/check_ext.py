"""Cross-check integer witness certificates and the native decision coverage."""

from itertools import product
from study_cm import AREA, HERE, OUT, FILES, cm, data, np, old, pd, dimension, margins
from expand import coarser, assignments
from publish_ext import read


def direct_states(d):
    states = set()
    for codes in product(range(d + 1), repeat=d):
        state = tuple(
            sorted(
                sum(1 << j for j, k in enumerate(codes) if k == v)
                for v in set(codes) - {0}
            )
        )
        if 0 < dimension(state, d) < d - 1:
            states.add(old.name(state))
    return states


def main():
    summary = read(HERE / "tables/Сводка.csv").set_index("id")
    replays = read(HERE / "tables/Повторы.csv")
    cover = read(HERE / "tables/Покрытие.csv")
    total = 0
    for i in FILES:
        frame, c, names, _ = data(i)
        d = len(names)
        path = OUT / str(i)
        labels = read(path / "labels.csv")
        assert len(c) == len(labels) and np.array_equal(
            frame.source_line, labels.source_line
        )
        y = labels.full.to_numpy() - 1
        F = old.exact_matrix(c, old.atom(d))
        support = margins(F, y) > 0.02 + 1e-12
        del F
        ix = {int(v): k for k, v in enumerate(frame.source_line)}
        states = read(path / "coverage.csv")
        raw = read(path / "native.csv")
        assert set(states[states.status == "fitted"]["mask"]) == set(
            raw[raw.test != "baseline"]["mask"]
        )
        cuts = states[states.status.isin(["descendant", "witness"])]
        for row in cuts.itertuples():
            u, v = ix[int(row.line_i)], ix[int(row.line_j)]
            assert y[u] != y[v] and support[u] and support[v]
            a, b = (list(map(int, c[k])) for k in (u, v))
            den = 2 * sum(a) * sum(b)
            diff = [x * sum(b) - z * sum(a) for x, z in zip(a, b)]
            s = old.spec(row.mask)
            projected = sum(
                abs(sum(w for j, w in enumerate(diff) if block >> j & 1)) for block in s
            )
            assert 10 * sum(map(abs, diff)) > den and 50 * projected <= den
            if row.status == "descendant":
                assert coarser(old.spec(row.parent), s)
        assert not states["mask"].duplicated().any()
        if d == 4:
            assert set(states["mask"]) == direct_states(4)
        assert cover[cover.id == i].family.sum() == summary.loc[i, "family"]
        if i in cm.IDS:
            total += len(c)
            for x in replays[replays.id == i].itertuples():
                rr = (
                    read(cm.real_dir(i) / f"outer/{i:02}_{x.model}_{x.rep:02}.csv")
                    .query("mode=='joint'")
                    .iloc[0]
                )
                assert np.allclose(
                    [rr.ari, rr.peer], [x.base_ARI, x.base_J], atol=1e-11
                )
        assert (
            summary.loc[i, "budget"] == (states.status == "budget").sum()
            and summary.loc[i, "outside_bank"] + len(states) == summary.loc[i, "family"]
        )
    assert total == 20953
    # Analytic row-distance fixture in a binary composition. A justified switch can pass the added test.
    x = np.array([0, 0.01, 0.01, 0.01, 0.3, 0.075, 0.075, 0.075, 0.50, 0.95])
    F = abs(x[:, None] - x)
    old_y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1])
    new = np.array([0, 0, 0, 0, 0, 1, 1, 1, 2, 2])
    bad, rescued = assignments(F, F, old_y, new, margins(F, old_y))
    assert bad and 0 in rescued
    c = read(OUT / "conditional.csv")
    assert all(len(set(g["mask"])) == len(g) for _, g in c.groupby(["id", "tag"]))
    print(
        "Verified every native rational certificate, 4-position enumeration, archived outer baselines, assignment rule and precinct coverage."
    )


if __name__ == "__main__":
    main()
