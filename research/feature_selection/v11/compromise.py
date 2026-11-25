from experiments11 import *


def assess(key):
    _, raw, ids = data(key)
    c, _ = canonical(raw, ids)
    grid = pd.read_csv(OUT / "real_grid" / (key + ".csv"))
    selections = {"primary": grid[grid.main].iloc[0]}
    for level in (10, 15, 20):
        col = f"c{level}"
        av = grid[grid[col] >= grid[col].max() - 0.02 - 1e-12].copy()
        av["S"] = av[["H", "M"]].min(axis=1)
        eligible = av[av.S >= av.S.max() - 0.02 - 1e-12]
        selections["target_" + str(level)] = eligible.sort_values(
            ["k", "q", "alg"]
        ).iloc[0]
    keys = {(r.alg, int(r.k)) for r in selections.values()}
    bits = atom(c.shape[1])
    F = exact_matrix(c, bits)
    labels = {k: fit(F, k)[0] for k in keys}
    scores = {k: {} for k in keys}
    for h, m in enumerate(v.MODELS):
        vals = {k: [] for k in keys}
        for i in range(12):
            x = draw(c, 70671201 + h * 1000 + i, m)
            D = exact_matrix(x, bits)
            for a in ("medoids", "hierarchy"):
                ks = sorted(k[1] for k in keys if k[0] == a)
                if not ks:
                    continue
                for k, (z, _) in v.fit_grid(D, ks, [a]):
                    y = labels[k]
                    sizes = np.bincount(y)
                    ar, p, g = overlap(y, z)
                    vals[k].append(
                        (
                            ar,
                            g[sizes.argmax()],
                            g[sizes <= np.median(sizes)].mean(),
                            np.nan_to_num(p).mean(),
                        )
                    )
        for k in keys:
            values = np.mean(vals[k], axis=0)
            for val, f in zip(values, ("ARI", "largestJ", "smallJ", "peerJ")):
                scores[k][f + "_" + m] = val
    save(
        "compromises",
        key,
        [
            dict(mode=tag, **r.to_dict(), **scores[r.alg, int(r.k)])
            for tag, r in selections.items()
        ],
    )


if __name__ == "__main__":
    import time

    keys = sys.argv[1:]
    while keys:
        for k in keys[:]:
            if (OUT / "real_grid" / (k + ".csv")).exists():
                assess(k)
                keys.remove(k)
        if keys:
            time.sleep(4)
