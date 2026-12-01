from run_tv import HERE, DEV, src, old, pd, np, write, crit
from engine_tv import group


def main():
    rows = []
    for i in DEV:
        _, raw, _, _, _ = src(i)
        D = old.exact_matrix(raw, old.atom(raw.shape[1]))
        n = len(D)
        G = D <= 0.05
        count = G.sum(1)
        free = np.ones(n, bool)
        y = np.zeros(n, int)
        k = 0
        for _ in range(79):
            lead = np.argmax(np.where(free, count, -1))
            ix = np.flatnonzero(free & G[lead])
            if len(ix) < 12 or free.sum() - len(ix) < 12:
                break
            k += 1
            y[ix] = k
            free[ix] = False
            count -= G[:, ix].sum(1)
        fold = np.random.default_rng(97831).permutation(n) % 8
        parts = [group(D, np.flatnonzero(y == h), fold) for h in range(k + 1)]
        size = np.bincount(y)
        q = np.quantile(np.concatenate([s[0] for s in parts]), 0.95)
        cov = size[[b + crit(k + 1) * s <= 0.1 + 1e-12 for _, b, s in parts]].sum() / n
        expected = (
            pd.read_csv(HERE / f"out/{i:02}/reach.csv")
            .query("k==80 and level==10")
            .iloc[0]
        )
        assert np.isclose(cov, expected.ball) and k + 1 == expected.used
        rows.append(
            dict(
                file=i,
                k=k + 1,
                C10=cov,
                q=q,
                rest_n=size[0],
                rest_fraction=size[0] / n,
                rest_q=parts[0][1],
                rest_pair_fraction=size[0] * (size[0] - 1) / np.sum(size * (size - 1)),
                sil=old.silhouette(D, y, k + 1),
            )
        )
    write(HERE / "balls.csv", rows)


if __name__ == "__main__":
    main()
