from study import *


def main():
    out = []
    for sc in range(1, 8):
        for i in range(9):
            c, y = sample(sc, i)
            c, _ = old.canonical(c, list(map(str, range(c.shape[1]))))
            D = old.exact_matrix(c, old.atom(c.shape[1]))
            rows = pd.read_csv(OUT / "fresh" / f"{sc}_{i}.csv")
            u, w = np.triu_indices(len(y), 1)
            same = y[u] == y[w]
            for r in rows.itertuples():
                z = old.fit(D, (r.alg, int(r.k)))[0]
                together = z[u] == z[w]
                assert abs(old.overlap(y, z)[0] - r.ari) < 1e-12
                out.append(
                    dict(
                        sc=sc,
                        rep=i,
                        mode=r.mode,
                        split=1 - together[same].mean(),
                        merged=together[~same].mean(),
                        coarse_ARI=old.overlap(y // 2, z)[0]
                        if sc in (6, 7)
                        else np.nan,
                        fine_ARI=r.ari,
                    )
                )
    save("controls", "split_merge", out)


if __name__ == "__main__":
    main()
