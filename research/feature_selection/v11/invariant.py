from distances import *
from math import lcm


def verify(sc, i):
    c, _, blocks = development(sc, i)
    n, d = c.shape
    s = truth_state(d, blocks)
    full = atom(d)
    rows = []
    baseline = {}
    for mode in ("original", "ordinary_H", "ordinary_M", "tied_H", "tied_M"):
        for rep in range(1 if mode == "original" else 6):
            mod = "hyper" if mode.endswith("H") else "multi"
            seed = 39273621 + 1000 * (mod == "multi") + rep
            if mode == "original":
                a = c
            elif mode.startswith("ordinary"):
                a = stage_a.draw(c, seed, mod)
            else:
                b = stage_a.draw(counts(c, s), seed, mod)
                sizes = [val.bit_count() for val in s]
                factor = lcm(*sizes)
                a = np.empty_like(c)
                for j, mask in enumerate(s):
                    for k in range(d):
                        if mask >> k & 1:
                            a[:, k] = b[:, j] * factor // sizes[j]
            p = stage_a.shares(a)
            raw = dist(p)
            raw_s = dist(project(p, s))
            D = exact_matrix(a, full)
            Ds = exact_matrix(a, s)
            loss = losses(a, s)
            identical = np.array_equal(D, Ds)
            if loss["exact"]:
                assert identical
            for fmt, F, G in [("float", raw, raw_s), ("rational", D, Ds)]:
                for (ident, (y, _)), (_, (z, _)) in zip(
                    v.fit_grid(F, KS), v.fit_grid(G, KS)
                ):
                    literal = np.array_equal(y, z)
                    ar = overlap(y, z)[0]
                    if np.array_equal(F, G):
                        assert literal and abs(ar - 1) < 1e-12
                    if mode == "original":
                        baseline[(fmt, ident)] = (y, z)
                    yy, zz = baseline[(fmt, ident)]
                    rows.append(
                        dict(
                            draw=mode,
                            rep=rep,
                            fmt=fmt,
                            alg=ident[0],
                            k=ident[1],
                            same_matrix=np.array_equal(F, G),
                            raw_max=float(np.max(np.abs(F - G))),
                            same_labels=literal,
                            ari=ar,
                            ARI_base=overlap(yy, y)[0],
                            ARI_reduced=overlap(zz, z)[0],
                            **loss,
                        )
                    )
    save("invariants", dataset_key(sc, i), rows)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        verify(*map(int, arg.split("_")))
