"""Remove only the change in distance from each candidate's individual decision."""

from assignment_audit import HERE, IDS, Draw, old, ext, flags, read, np, pd


def run(i):
    directory = HERE / "results" / str(i)
    jobs = read(directory / "audit.csv")
    path = directory / "full_only.csv"
    results = read(path).to_dict("records") if path.exists() else []
    done = {r["mask"] for r in results}
    todo = jobs[~jobs["mask"].isin(done)]
    if not len(todo):
        return
    dr = Draw(i, "native")
    F, y, p = dr.F, dr.y, dr.core_margin
    for r in todo.itertuples():
        W = old.exact_matrix(dr.c, dr.local(r.mask))
        z = old.fit(W, (r.alg, int(r.k)))[0]
        a = ext.margins(F, z)
        b = ext.margins(W, z)
        rejected = flags(p, a, b)
        if r.rescued:
            _, rest = ext.assignments(F, W, y, z, p)
            rejected[np.array(rest, dtype=int)] = False
        assert rejected.sum() == r.rejected
        n0, rest0 = ext.assignments(F, F, y, z, p)
        shadow = (p > 0.02 + 1e-12) & (a <= 1e-12)
        assert shadow.sum() == n0
        shadow[np.array(rest0, dtype=int)] = False
        results.append(
            dict(
                id=i,
                source=r.source,
                mask=r.mask,
                full_only_rejected=int(shadow.sum()),
                persist_without_compression=int((shadow & rejected).sum()),
                arise_with_compression=int((~shadow & rejected).sum()),
                vanish_with_compression=int((shadow & ~rejected).sum()),
                full_only_rescued=len(rest0),
            )
        )
    pd.DataFrame(results).to_csv(path, index=False)


if __name__ == "__main__":
    for i in IDS:
        run(i)
