"""Conditional exchange of single coordinates, and external known-signal checks."""

from graph import *
from itertools import combinations
from scipy.spatial.distance import cdist


def more(i):
    f, c, names, p, z = dataset(i)
    a, order = old.canonical(c, names)
    ix = old.panel(len(c), 144)
    a = a[ix]
    atoms = set(old.atom(len(names)))
    small = np.argsort((a / a.sum(1, keepdims=True)).mean(0), kind="stable")[:4]
    hs = scales(len(a))
    K = max(hs)
    lookup = {j: fast(a, tuple(sorted(atoms - {1 << int(j)})), K) for j in small}
    base = fast(a, tuple(sorted(atoms)), K)
    rows = []
    oracle = []
    for j, k in combinations(small, 2):
        for h in hs:
            jj = jac(lookup[j], lookup[k], h)
            a1 = jac(lookup[j], base, h)
            a2 = jac(lookup[k], base, h)
            rows.append(
                dict(
                    file=i,
                    h=h,
                    x=names[order[j]],
                    y=names[order[k]],
                    exchange_J=jj.mean(),
                    exchange_q99=np.quantile(1 - jj, 0.99),
                    omit_x_J=a1.mean(),
                    omit_y_J=a2.mean(),
                )
            )
    if p is not None:
        saved = pd.read_csv(
            HERE / "results/native/summary" / f"{i}.csv",
            dtype={"s": str, "structural": str, "nominee": str},
        )
        row = saved.query("arm=='local' and mode=='adaptive'").iloc[0]
        L = cdist(p, p, "cityblock") / 2
        np.fill_diagonal(L, np.inf)
        radius = np.sort(L, axis=1)
        dim = c.shape[1]
        raw = c
        hs = scales(len(c))
        nn = len(c)
        for stage, s in [
            ("full", old.name(old.atom(dim))),
            ("nominee", row.nominee),
            ("structural", row.structural),
            ("final", row.s),
        ]:
            G = fast(raw, old.spec(s), max(hs))
            for h in hs:
                ok = (
                    L[np.arange(nn)[:, None], G[:, :h]]
                    <= radius[:, h - 1, None] + 1e-12
                )
                strata = {"все": np.ones(nn, bool)}
                if z is not None:
                    for group in np.unique(z):
                        strata[f"тип {group}"] = z == group
                    if (i - 200) // 4 == 4:
                        strata["редкий подтип"] = z % 2 == 1
                        strata["обычный подтип"] = z % 2 == 0
                for area, mask in strata.items():
                    if mask.any():
                        oracle.append(
                            dict(
                                file=i,
                                stage=stage,
                                s=s,
                                h=h,
                                area=area,
                                rows=int(mask.sum()),
                                latent_neighborhood=ok[mask].mean(),
                                same_type=np.mean(z[G[mask, :h]] == z[mask, None])
                                if z is not None
                                else np.nan,
                            )
                        )
    return rows, oracle
