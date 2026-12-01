from run_tv import HERE, src, DEV, read, write, np


def run():
    out = []
    for i in DEV:
        f, c, names, _, _ = src(i)
        p = c / c.sum(1, keepdims=True)
        path = HERE / "out" / f"{i:02}"
        y = read(path / "labels.csv").candidate.to_numpy()
        tree = np.zeros(len(names), int)
        active = tree.copy()
        affected = tree.copy()

        def visit(ix):
            if len(ix) < 24:
                return
            x = p[ix]
            lo, hi = np.quantile(x, [0.1, 0.9], axis=0)
            j = np.lexsort((np.arange(len(names)), -np.ptp(x, axis=0), -(hi - lo)))[0]
            tree[j] += 1
            if len(np.unique(y[ix])) > 1:
                active[j] += 1
                affected[j] += len(ix)
            sort = ix[np.lexsort((ix, x[:, j]))]
            mid = len(ix) // 2
            visit(sort[:mid])
            visit(sort[mid:])

        visit(np.arange(len(c)))
        for j, n in enumerate(names):
            out.append(
                dict(
                    file=i,
                    column=j + 1,
                    feature=n,
                    tree_splits=tree[j],
                    candidate_splits=active[j],
                    split_visits=affected[j],
                    inactive_family=tree[j] == 0,
                )
            )
    write(HERE / "axes.csv", out)


if __name__ == "__main__":
    run()
