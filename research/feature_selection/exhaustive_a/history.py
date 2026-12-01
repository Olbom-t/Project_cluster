"""Audit the candidate list to which frozen direction A applied its metric gate."""

from functools import lru_cache
from math import comb
from inputs import HERE, AREA, IDS, old, pd, real_dir
from solver import dimension, family_size


@lru_cache(None)
def stirling(n, k):
    if n == 0:
        return int(k == 0)
    if k == 0 or k > n:
        return 0
    return k * stirling(n - 1, k) + stirling(n - 1, k - 1)


def kind(s, d):
    if sum(s) == (1 << d) - 1:
        return "closed"
    return "direct" if all(b.bit_count() == 1 for b in s) else "mixed"


def main():
    before, coverage, comparison = [], [], []
    frontier = pd.read_csv(HERE / "frontier.csv", dtype={"s": str})
    for i in IDS:
        stats = pd.read_csv(HERE / "summary.csv").set_index("id").loc[i]
        n, d = int(stats.n), int(stats.d)
        grid = pd.read_csv(real_dir(i) / f"B_screen/{i:02}.csv", dtype={"s": str})
        pool = set(grid.s)
        if i <= 12:
            arc = pd.read_csv(
                AREA / f"v11/results/historical_candidates/{i:02}.csv", dtype={"s": str}
            )
            arc = arc[(arc.dim > 0) & (arc.dim < d - 1)].drop_duplicates("s")
            assert set(arc.s) == pool
            source = "v11/historical_candidates"
        else:
            win = pd.read_csv(real_dir(i) / f"A/{i:02}.csv", dtype={"s": str}).iloc[0]
            assert win.s == old.name(old.atom(d))
            source = "EV1/B_screen (reconstructed A pool)"
        for mask in sorted(pool):
            s = old.spec(mask)
            before.append(
                dict(
                    id=i,
                    s=mask,
                    dimension=dimension(s, d),
                    family=kind(s, d),
                    source=source,
                )
            )
        total = 0
        for r in range(1, d - 1):
            counts = {
                "closed": stirling(d, r + 1),
                "direct": comb(d, r),
                "mixed": sum(comb(d, h) * stirling(h, r) for h in range(r + 1, d)),
            }
            for typ, size in counts.items():
                used = sum(
                    dimension(old.spec(s), d) == r and kind(old.spec(s), d) == typ
                    for s in pool
                )
                assert used <= size
                total += size
                coverage.append(
                    dict(
                        id=i,
                        dimension=r,
                        family=typ,
                        total=size,
                        previous_A=used,
                        outside_previous_A=size - used,
                    )
                )
        assert total == family_size(d)
        for row in frontier[
            (frontier.id == i) & (frontier.dimension < d - 1)
        ].itertuples():
            comparison.append(
                dict(id=i, s=row.s, dimension=row.dimension, previous_A=row.s in pool)
            )
    for file, rows in [
        ("previous_A", before),
        ("coverage", coverage),
        ("frontier_history", comparison),
    ]:
        pd.DataFrame(rows).to_csv(HERE / (file + ".csv"), index=False)


if __name__ == "__main__":
    main()
