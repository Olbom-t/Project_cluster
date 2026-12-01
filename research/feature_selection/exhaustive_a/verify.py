"""Verify every native witness directly and test enumeration independently."""

from fractions import Fraction
from itertools import product, permutations
from inputs import HERE, IDS, src, old, pd, np
from solver import exact_search, dimension, family_size


def raw_fraction(a, b, s):
    ni, nj = sum(a), sum(b)
    dif = [x * nj - y * ni for x, y in zip(a, b)]
    num = sum(map(abs, dif)) - sum(
        abs(sum(v for j, v in enumerate(dif) if block >> j & 1)) for block in s
    )
    return Fraction(num, 2 * ni * nj)


def brute(counts):
    d = len(counts[0])
    # Each value labels a block. Zero marks omitted positions.
    states = {
        tuple(
            sorted(
                sum(1 << j for j, k in enumerate(labels) if k == v)
                for v in set(labels) - {0}
            )
        )
        for labels in product(range(d + 1), repeat=d)
    }
    states = {s for s in states if 0 < dimension(s, d) < d - 1}
    assert len(states) == family_size(d)
    return {
        s
        for s in states
        if max(raw_fraction(a, b, s) for a, b in permutations(counts, 2))
        <= Fraction(1, 50)
    }


def main():
    for counts in [
        [[25, 25, 25, 25], [27, 23, 25, 25], [25, 25, 25, 25]],
        [[30, 20, 20, 30], [33, 17, 20, 30], [31, 22, 18, 29]],
        [[5, 5, 5, 5], [5, 5, 5, 5]],
    ]:
        got = exact_search(np.array(counts))
        accepted = {s for s, v in got.items() if v[0] and dimension(s, 4) < 3}
        assert accepted == brute(counts)
    frontier = pd.read_csv(HERE / "frontier.csv", dtype={"s": str})
    cert = pd.read_csv(HERE / "basis.csv", dtype={"s": str})
    replays = pd.read_csv(HERE / "replays.csv")
    n = 0
    for i in IDS:
        f, c, names, _, _ = src(i)
        n += len(c)
        d = len(names)
        rows = dict(zip(f.source_line, [list(map(int, r)) for r in c]))
        for data in (frontier, cert):
            for r in data[data.id == i].itertuples():
                q = raw_fraction(
                    rows[r.source_line_i], rows[r.source_line_j], old.spec(r.s)
                )
                assert q == Fraction(r.numerator, r.denominator)
                assert (q <= Fraction(1, 50)) == getattr(r, "tv_ok", False)
        b = cert[cert.id == i]
        assert len(b) == d * (d - 1) and b.s.nunique() == len(b)
        for r in b[b.attains_min].itertuples():
            # Reuse the archived independent all-pair routine to cross-check the
            # optimum per file. Tied masks already have their exact native scans.
            q = old.losses(c, old.spec(r.s))
            assert abs(q["maxloss"] - r.loss) < 1e-14
            break
        z = replays[replays.id == i]
        assert len(z) == 32 and z[["model", "rep"]].drop_duplicates().shape[0] == 32
        assert (
            z.same_as_native.all() and z.TV.eq(0).all() and (z.ARI == z.ARI_base).all()
        )
    assert n == 20953
    print(
        "OK: independent brute force, threshold equality, native rational witnesses, ten optima, 320 replays and 20953 precincts."
    )


if __name__ == "__main__":
    main()
