from study import *
from search import seed as prior_seed
from scipy.stats import rankdata


def native(c):
    # Literal full-profile components. Archive screenings can be skipped since
    # the full-profile resolution never consults the candidate bank.
    ix = old.v.panels(len(c))[0]
    if len(ix) > 144:
        ix = np.sort(np.random.default_rng(71838).choice(ix, 144, replace=False))
    a = c[ix]
    raw = old.stage_a.shares(a)
    F = old.dist(raw)
    cap = selection(c, base=441000, grid=[3, 5, 8, 12], reps=8)[1]
    ks = [k for k in (3, 5, 8, 12) if k <= cap]
    z = dict(old.v.fit_grid(F, ks))
    q = {}
    ars = defaultdict(list)
    u, w = np.triu_indices(len(a), 1)
    for ident, (y, _) in z.items():
        q[ident] = np.quantile(F[u[y[u] == y[w]], w[y[u] == y[w]]], 0.95)
    for model in old.v.MODELS:
        for i in range(3):
            X = old.dist(
                old.stage_a.shares(old.draw(a, prior_seed(445000, model, i), model))
            )
            for ident, (y, _) in old.v.fit_grid(X, ks):
                ars[ident].append(old.overlap(z[ident][0], y)[0])
    choices = list(z)
    while True:
        qr = rankdata([q[z] for z in choices], method="min")
        sr = rankdata(
            [-min(np.mean(ars[z][:3]), np.mean(ars[z][3:])) for z in choices],
            method="min",
        )
        best = min(
            zip(choices, qr, sr),
            key=lambda v: (max(v[1:]), min(v[1:]), v[0][1], q[v[0]], v[0][0]),
        )[0]
        if best[1] == max(z[1] for z in choices):
            break
        choices = [z for z in choices if z[1] <= best[1]]
    tr = old.Trial(c)
    v10 = old.select_grid(tr.stage(tr.bits))
    tr = old.Pipeline(c, [str(i) for i in range(c.shape[1])])
    v11 = old.choose_resolution(tr.grid(tr.bits))
    return dict(v9=best, v10=key(v10), v11=key(v11))


def fresh_controls(sc, i):
    c, y = sample(sc, i)
    canon, order = old.canonical(c, list(map(str, range(c.shape[1]))))
    orig = pd.read_csv(OUT / "fresh" / f"{sc}_{i}.csv").iloc[0]
    ident = (orig.alg, int(orig.k))
    F = old.exact_matrix(canon, old.atom(c.shape[1]))
    ref = old.fit(F, ident)[0]
    data = []
    for version, cfg in native(c).items():
        D = F if version == "v11" else old.dist(old.stage_a.shares(c))
        z = old.fit(D, cfg)[0]
        data.append(
            dict(
                version=version,
                alg=cfg[0],
                k=cfg[1],
                ari=old.overlap(y, z)[0] if y is not None else np.nan,
            )
        )
    save("native", f"{sc}_{i}", data)
    records = []
    for intensity in (0.70, 0.95):
        for h, model in enumerate(old.v.MODELS):
            for j in range(3):
                x = old.draw(
                    canon,
                    1208040 + j + 10000 * h + 100 * i + sc * 100000,
                    model,
                    intensity,
                )
                x, _ = old.canonical(x, [str(t) for t in order])
                rows, labs = evaluate(x)
                r, _ = setting(rows)
                records.append(
                    dict(
                        fraction=intensity,
                        model=model,
                        rep=j,
                        alg=r["alg"],
                        k=r["k"],
                        ari_joint=old.overlap(ref, labs[key(r)])[0],
                        ari_fixed=old.overlap(ref, labs[ident])[0],
                        truth=old.overlap(y, labs[key(r)])[0]
                        if y is not None
                        else np.nan,
                    )
                )
    save("intensity", f"{sc}_{i}", records)


def grid_diag(i):
    code = f"{i:02}"
    f, c, ids = old.data(code)
    c = old.canonical(c, ids)[0]
    bits = old.atom(c.shape[1])
    labels = {k: z[0] for k, z in old.v.fit_grid(old.exact_matrix(c, bits), GRID)}
    output = []
    grp = []
    for h, model in enumerate(old.v.MODELS):
        metrics = defaultdict(list)
        gm = defaultdict(list)
        pm = defaultdict(list)
        for j in range(12):
            x = old.draw(c, 8871200 + i * 1000 + h * 100000 + j, model)
            D = old.exact_matrix(x, bits)
            for ident, (yy, _) in old.v.fit_grid(D, GRID):
                ar, p, g = chance(labels[ident], yy, 4512 + j)
                metrics[ident].append(ar)
                pm[ident].append(p)
                gm[ident].append(g)
        for ident, ar in metrics.items():
            alg, k = ident
            p = np.mean(pm[ident], 0)
            g = np.mean(gm[ident], 0)
            sz = np.bincount(labels[ident])
            output.append(
                dict(
                    alg=alg,
                    k=k,
                    model=model,
                    ari=np.mean(ar),
                    se=np.std(ar, ddof=1) / np.sqrt(len(ar)),
                    peer=p.mean(),
                    weak=np.mean(p < 0.5),
                    weak_groups=np.mean(g < 0.5),
                    smallJ=np.mean(g[sz <= np.median(sz)]),
                    largeJ=g[sz.argmax()],
                )
            )
            grp.extend(
                dict(
                    alg=alg,
                    k=k,
                    model=model,
                    group=b + 1,
                    J=g[b],
                    weak=(p[labels[ident] == b] < 0.5).mean(),
                )
                for b in range(k)
            )
    save("fixed_grid", code, output)
    save("fixed_groups", code, grp)


if __name__ == "__main__":
    for i in range(1, 13):
        if not (OUT / "fixed_groups" / f"{i:02}.csv").exists():
            grid_diag(i)
        print("grid", i, flush=True)
    for sc in range(1, 9):
        for i in range(9):
            fresh_controls(sc, i)
        print("synthetic", sc, flush=True)
