"""Post-decision measurement. True labels and independent counts never enter TD1."""

from criterion import tree, leaves, classify, shares, concordance, bank, ballot_split
from td1_runs import (
    np,
    pd,
    old,
    generate,
    OUT,
    read,
    write,
    DEV,
    src,
    structural,
)
from oracle import estimates
from sklearn.metrics import adjusted_rand_score


def repeat_counts(p, N, sc, rng):
    if sc == 8:
        a = np.stack(
            [
                rng.multinomial(int(n // 2), [x[0], x[1], x[2], x[3] + x[4]])
                for n, x in zip(N, p)
            ]
        )
        return np.c_[2 * a[:, :3], a[:, 3], a[:, 3]]
    return np.stack([rng.multinomial(int(n), x) for n, x in zip(N, p)])


def gen_diagnostics():
    records = []
    replications = []
    for source in sorted((OUT / "synthetic").glob("*.csv")):
        tab = read(source)
        row = tab.query("role=='TD1'").iloc[0]
        n, sc, j = map(int, (row.n, row.sc, row.rep))
        vals = [generate(sc, 4 * j + b, 4100 + n) for b in range(n // 100)]
        c = np.vstack([v[0] for v in vals])
        p = np.vstack([v[1] for v in vals])
        z = None if vals[0][2] is None else np.concatenate([v[2] for v in vals])
        rng = np.random.default_rng([902321, n, sc, j])
        other = repeat_counts(p, c.sum(1), sc, rng)
        a = old.atom(c.shape[1])
        s = old.spec(row.s)
        chosen = old.spec(row.nom)
        sets = {"full": a, "TD1": s, "nominee": chosen}
        if sc in (3, 5):
            sets["OL1_locked"] = (1, 2)
        for role, mask in sets.items():
            obs, mse = estimates(c, p, mask)
            rr = dict(
                n=n,
                sc=sc,
                rep=j,
                role=role,
                s=old.name(mask),
                mse=mse,
                obs_mse=obs,
                in_bank=mask in bank(c.shape[1]),
                recovered=mask == s,
                ARI_known=np.nan,
                ARI_auto=np.nan,
            )
            if role == "OL1_locked":
                cc, order = old.canonical(c, [f"x{k + 1}" for k in range(c.shape[1])])
                yy = old.fit(
                    old.exact_matrix(cc, old.backmap(mask, order)),
                    ("medoids" if sc == 3 else "hierarchy", 2),
                )[0]
                rr.update(
                    ARI_known=adjusted_rand_score(z, yy),
                    ARI_auto=adjusted_rand_score(z, structural(cc, mask, order)[1]),
                )
            else:
                match = tab[tab.role == role].iloc[0]
                rr.update(ARI_known=match.ARI_known, ARI_auto=match.ARI_auto)
            records.append(rr)
        idx = np.random.default_rng(70219).permutation(n)
        nc = min(360, 2 * n // 3)
        audit = idx[nc : nc + min(180, n - nc)]
        train = idx[:nc]
        model = tree(c[train])
        levels = np.array(sorted(leaves(model)))
        for dataset, ix in [("training", train[: len(audit)]), ("held_out", audit)]:
            first = classify(model, shares(c[ix]))
            second = classify(model, shares(other[ix]))
            rr = dict(
                n=n,
                sc=sc,
                rep=j,
                view=dataset,
                k_reference=len(levels),
                supported=False,
                true_ARI=np.nan,
                coarse_ARI=np.nan,
                worst_J=np.nan,
                independent_ARI=np.nan,
                U_same=np.nan,
                U_independent=np.nan,
            )
            if len(levels) > 1:
                rr["independent_ARI"] = adjusted_rand_score(first, second)
                if z is not None:
                    rr["true_ARI"] = adjusted_rand_score(z[ix], first)
                    matrix = pd.crosstab(z[ix], first).to_numpy()
                    rr["worst_J"] = (
                        (
                            matrix
                            / (matrix.sum(0)[None, :] + matrix.sum(1)[:, None] - matrix)
                        )
                        .max(1)
                        .min()
                    )
                    if sc in (10, 13):
                        rr["coarse_ARI"] = adjusted_rand_score(z[ix] // 2, first)
                if (np.bincount(first, minlength=8)[levels] >= 3).all():
                    rr["supported"] = True
                    weights = np.bincount(first, minlength=8)[levels] / len(ix)
                    for field, cc in [("U_same", c), ("U_independent", other)]:
                        u = concordance(old.exact_matrix(cc[ix], a), first, levels)
                        rr[field] = u @ weights
            replications.append(rr)
    write(OUT / "audit/latent.csv", records)
    write(OUT / "audit/views.csv", replications)


def real_diagnostics():
    rows = []
    for i in DEV:
        _, c, names, _, _ = src(i)
        p = shares(c)
        N = c.sum(1)
        ok = N > 1
        A, B = ballot_split(c[ok])
        pa, pb = shares(A), shares(B)
        for j, name in enumerate(names):
            noise = np.mean(p[ok, j] * (1 - p[ok, j]) / (N[ok] - 1))
            var = p[ok, j].var(ddof=1)
            h = lambda v: v - np.mean(v)
            cov = np.dot(h(pa[:, j]), h(pb[:, j])) / (len(pa) - 1)
            rows.append(
                dict(
                    file=i,
                    column=j + 1,
                    name=name,
                    mean=p[:, j].mean(),
                    variance=var,
                    noise=noise,
                    latent_variance=var - noise,
                    relative_noise=noise / var if var > 0 else np.nan,
                    half_covariance=cov,
                    n_noise=ok.sum(),
                    B=np.nan,
                    W=np.nan,
                    interpretation="Типовая роль не установлена. Весь состав сохранён.",
                )
            )
    write(OUT / "audit/real_variance.csv", rows)


if __name__ == "__main__":
    assert len(list((OUT / "synthetic").glob("*.csv"))) == 384
    gen_diagnostics()
    real_diagnostics()
