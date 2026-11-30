"""Factor diagnostics on archived TD1 seeds. No changes to either selector."""

from run_mv import HERE, np, pd, generate
from criterion import axes, ballot_split, shares
from diptest import diptest
from sklearn.metrics import adjusted_rand_score as ari


def run():
    rows = []
    for n in (100, 400):
        for sc in (3, 5):
            for j in range(32):
                blocks = [generate(sc, 4 * j + b, 4100 + n) for b in range(n // 100)]
                c = np.vstack([v[0] for v in blocks])
                theta = np.vstack([v[1] for v in blocks])
                z = np.concatenate([v[2] for v in blocks])
                ix = np.random.default_rng(70219).permutation(n)
                dev = ix[: 2 * n // 3]
                ac, bc = ballot_split(c[ix])
                p = shares(c)
                N = c.sum(1)
                for panel, pos in [
                    ("fold", dev[np.arange(len(dev)) % 3 != 0]),
                    ("dev", dev),
                    ("whole", ix),
                ]:
                    for view in ("full", "half", "latent"):
                        if view == "half":
                            take = np.argsort(ix)[pos]
                            v = shares(ac[take])
                            num = ac[take].sum(1)
                        else:
                            v = (p if view == "full" else theta)[pos]
                            num = N[pos]
                        ps = []
                        rng = np.random.default_rng([70221, 1])
                        ax = axes(4)
                        for _ in range(2):
                            w = v + (
                                rng.uniform(-0.5, 0.5, v.shape) / num[:, None]
                                if view != "latent"
                                else 0
                            )
                            ps.append(
                                [
                                    diptest(np.ascontiguousarray(x))[1]
                                    for x in (w @ ax.T).T
                                ]
                            )
                        prob = np.max(ps, axis=0)
                        y = z[pos]
                        contrast = v[:, 0] - v[:, 1]
                        sep = abs(contrast[y == 1].mean() - contrast[y == 0].mean())
                        within = np.sqrt(
                            np.mean([contrast[y == h].var() for h in (0, 1)])
                        )
                        # Midpoint is an oracle-only diagnostic of measurement degradation.
                        pivot = 0.03
                        rows.append(
                            dict(
                                sc=sc,
                                n=n,
                                rep=j,
                                panel=panel,
                                m=len(pos),
                                view=view,
                                single_min=prob[:4].min(),
                                pair_min=prob[4:].min(),
                                signal_pair=prob[4],
                                raw=(prob.min() <= 0.05),
                                axes_only=(prob.min() <= 0.05 / len(ax)),
                                root=(prob.min() <= 0.05 / (3 * len(ax))),
                                true_axis_raw=prob[4] <= 0.05,
                                single_root=prob[:4].min() <= 0.05 / (3 * len(ax)),
                                effect=sep / within,
                                oracle_mid_ARI=ari(y, contrast > pivot),
                            )
                        )
    pd.DataFrame(rows).to_csv(HERE / "ablations.csv", index=False)


if __name__ == "__main__":
    run()
