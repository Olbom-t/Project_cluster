"""Measure partial contraction on all originally protected cross-group pairs for sampled masks."""

from sweep import HERE, IDS, Draw, read, np, operations
import pandas as pd


def run():
    rows = []
    for i in IDS:
        directory = HERE / "results" / str(i)
        dr = Draw(i, "native")
        core = np.flatnonzero(dr.core_margin > 0.02 + 1e-12)
        u, v = np.triu_indices(len(core), 1)
        u = core[u]
        v = core[v]
        keep = (dr.y[u] != dr.y[v]) & (dr.F[u, v] > 0.10 + 1e-12)
        u, v = u[keep], v[keep]
        f = dr.F[u, v]
        x = dr.c[:, np.argsort(dr.order)]
        n = x.sum(1)
        den = 2 * n[u] * n[v]
        numer = np.rint(f * den).astype(np.int64)
        for mask in read(directory / "sample.csv")["mask"]:
            a, b, c = operations(mask)

            def delta(h):
                return x[u, h] * n[v] - x[v, h] * n[u]

            za, zb, zc = delta(a), delta(b), delta(c)
            loss = abs(za) + abs(zb) - abs(za + zb) + abs(zc)
            w = (numer - loss) / den
            assert np.min(w) > 0.02 + 1e-12
            largest = np.argmax(loss / den)
            rows.append(
                dict(
                    id=i,
                    mask=mask,
                    protected_pairs=len(w),
                    collapse_2=0,
                    cross_10=int((w <= 0.10 + 1e-12).sum()),
                    loss_gt2=int((loss / den > 0.02 + 1e-12).sum()),
                    maximum_loss=(loss / den)[largest],
                    F=f[largest],
                    W=w[largest],
                    line_i=dr.f.source_line.iloc[u[largest]],
                    line_j=dr.f.source_line.iloc[v[largest]],
                )
            )
    pd.DataFrame(rows).to_csv(HERE / "results" / "pair_losses.csv", index=False)


if __name__ == "__main__":
    run()
