from experiment import (
    HERE,
    DEV,
    src,
    read,
    write,
    old,
    np,
    measures,
    ProcessPoolExecutor,
)
from local import shape, ancestry


def audit(i):
    folder = HERE / "results" / f"{i:02}"
    states = read(folder / "native.csv")
    f, raw, ids, _, _ = src(i)
    n = len(f)
    F = old.exact_matrix(raw, old.atom(len(ids)))
    o = old.order_matrix(F)
    lab = read(folder / "labels.csv")
    assert list(f.uik) == list(lab.uik) and list(f.source_line) == list(lab.source_line)
    groups = []
    concentration = []
    for row in states.itertuples():
        y = lab[row.mode + "_" + row.arm].to_numpy() - 1
        assert np.array_equal(np.unique(y), np.arange(row.k))
        g = measures(F, o, y)
        assert all(
            abs(g[key] - getattr(row, key)) < 1e-10
            for key in ("q", "c5", "c10", "c15", "c20", "sil", "worst")
        )
        items = []
        for h, (sz, q, upper) in enumerate(g["groups"]):
            ix = np.flatnonzero(y == h)
            a, b = np.triu_indices(len(ix), 1)
            dist = F[ix[a], ix[b]]
            items.append(
                dict(
                    file=i,
                    arm=row.arm,
                    mode=row.mode,
                    group=h + 1,
                    n=len(ix),
                    Q=q,
                    upper=upper,
                    far10=int((dist > 0.10 + 1e-12).sum()),
                    far20=int((dist > 0.20 + 1e-12).sum()),
                    pairs=len(dist),
                )
            )
        groups.extend(items)
        conc = dict(file=i, mode=row.mode, arm=row.arm)
        for col in ("far10", "far20"):
            nums = np.array([v[col] for v in items])
            h = np.argmax(nums)
            conc[col + "_max_pairs"] = int(nums[h])
            conc[col + "_share"] = nums[h] / max(1, nums.sum())
            conc[col + "_population_fraction"] = nums[h] / (n * (n - 1) / 2)
        concentration.append(conc)
        if row.arm in ("B", "D"):
            start = (
                lab[row.mode + "_" + ("A" if row.arm == "B" else "C")].to_numpy() - 1
            )
            base = measures(F, o, start)
            assert (
                g["k"] <= base["k"] and shape(g, base) and ancestry(start, y, base, g)
            )
            assert sum(np.bincount(y) < 12) <= sum(np.bincount(start) < 12)
    write(folder / "groups.csv", groups)
    write(folder / "concentration.csv", concentration)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(audit, DEV))
