"""Enumerate all one-dimensional open and closed compositions."""

from screening import ALL, D, IDS, OUT, Draw, exact_guard, name, np, old, pd


def scan(i):
    path = OUT / str(i)
    p = np.loadtxt(path / "pairs.txt", dtype=np.int64, ndmin=2)
    subs = np.zeros((1 << D, len(p)), dtype=np.int64)
    for s in range(1, 1 << D):
        b = s & -s
        subs[s] = subs[s - b] + p[:, 3 + b.bit_length() - 1]
    direct = {}
    undecided = []
    dr = None
    for s in range(1, ALL):
        for state, factor in [((s,), 25), ((s, ALL ^ s), 50)]:
            if len(state) == 2 and s > ALL ^ s:
                continue
            hits = np.flatnonzero(factor * np.abs(subs[s]) <= p[:, 2])
            mask = name(state)
            if hits.size:
                direct[mask] = p[hits[0], :2]
                continue
            if dr is None:
                dr = Draw(i, "native")
                core = np.flatnonzero(dr.core_margin > 0.02 + 1e-12)
                x = np.ascontiguousarray(dr.c[:, np.argsort(dr.order)])[core]
                n = x.sum(1)
                full = dr.F[np.ix_(core, core)]
                y = dr.y[core]
                lines = dr.f.source_line.to_numpy()[core]
            a, b = exact_guard(x, n, y, full, old.counts(x, state))
            if a >= 0:
                direct[mask] = lines[[a, b]]
            else:
                undecided.append(mask)
    assert len(direct) + len(undecided) == 24573
    pd.DataFrame(
        [(s, *v) for s, v in direct.items()], columns=["mask", "line_i", "line_j"]
    ).to_csv(path / "one_cert.csv.gz", index=False)
    pd.DataFrame({"mask": sorted(undecided)}).to_csv(path / "one_open.csv", index=False)
    print(i, len(direct), len(undecided), flush=True)


if __name__ == "__main__":
    for i in IDS:
        scan(i)
