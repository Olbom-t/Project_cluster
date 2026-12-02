"""Combine certified pairs without duplicates; preserve source and check every numerator."""

from screening import IDS, OUT, np, read, sys


def combine(i):
    path = OUT / str(i)
    core = np.loadtxt(path / "core.txt", dtype=np.int64)
    byline = {row[0]: row for row in core}
    cones = read(path / "cones.csv")
    old_pairs = set(
        map(tuple, cones.loc[cones.origin == "archive", ["line_i", "line_j"]].values)
    )
    panels = {}
    for filename in ["pairs.txt", "additional.txt", "refined.txt"]:
        for line in (path / filename).read_text().splitlines():
            a, b, den, *z = map(int, line.split())
            u, v = byline[a], byline[b]
            assert u[1] != v[1] and u[2] * v[2] == den
            assert np.array_equal(u[3:] * v[2] - v[3:] * u[2], z)
            assert sum(map(abs, z)) / (2 * den) > 0.1 + 1e-12
            panels[a, b] = line
    one = read(path / "one_cert.csv.gz")
    for a, b in (
        one[["line_i", "line_j"]].drop_duplicates().itertuples(index=False, name=None)
    ):
        if (a, b) not in panels:
            u, v = byline[a], byline[b]
            den = u[2] * v[2]
            z = u[3:] * v[2] - v[3:] * u[2]
            assert u[1] != v[1] and np.abs(z).sum() / (2 * den) > 0.1 + 1e-12
            panels[a, b] = " ".join(map(str, (a, b, den, *z)))
    (path / "historic_pairs.txt").write_text(
        "".join(panels[p] + "\n" for p in sorted(old_pairs))
    )
    (path / "final_pairs.txt").write_text("".join(s + "\n" for s in panels.values()))


if __name__ == "__main__":
    for i in list(map(int, sys.argv[1:])) or IDS:
        combine(i)
