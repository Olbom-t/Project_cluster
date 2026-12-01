from itertools import product
from engine_tv import Tree, crit, bound, LEVELS, np
from scipy.spatial.distance import pdist, squareform


def main():
    p = np.random.default_rng(55810).dirichlet([3, 5, 2], 192)
    D = squareform(pdist(p, "cityblock")) / 2
    tr = Tree(p, D)

    def cuts(v):
        a, b = tr.children[v]
        return [[v]] + ([i + j for i, j in product(cuts(a), cuts(b))] if a >= 0 else [])

    universe = cuts(0)
    tests = 0
    for k in (2, 3, 4, 5, 6, 8, 12):
        options = [x for x in universe if len(x) == k]
        for arm in ("5", "10", "15", "20", "C", "Q"):
            y, vs = tr.cut(k, arm)
            assert len(y) == 192 and (np.bincount(y) >= 12).all()
            if arm == "Q":

                def score(q):
                    m = sum(tr.pairs[q])
                    counts = tr.hist[q].sum(0)
                    return np.where(20 * counts >= 19 * m)[0][0]

                assert score(vs) == min(map(score, options))
            else:
                levels = (0.1, 0.15, 0.2) if arm == "C" else (float(arm) / 100,)

                def score(s):
                    a = np.array(s)
                    good = tr.q[a] + crit(k) * tr.se[a]
                    return tuple(tr.sizes[a][good <= l + 1e-12].sum() for l in levels)

                assert score(vs) == max(map(score, options))
                assert score(vs)[0] / 192 <= bound(D, levels[0], k) + 1e-12
            tests += 1
    print(f"{len(universe)} cuts; {tests} optima checked by enumeration")


if __name__ == "__main__":
    main()
