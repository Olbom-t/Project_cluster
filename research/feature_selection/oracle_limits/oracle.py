from generation_ol import *
from scipy.spatial.distance import squareform
from hashlib import sha256


def estimates(c, p, s):
    x = c / c.sum(1, keepdims=True)
    d = x.shape[1]
    out = np.zeros_like(x)
    missing = ((1 << d) - 1) ^ sum(s)
    blocks = (*s, missing) if missing else s
    for parity in (0, 1):
        test = np.arange(len(x)) % 2 == parity
        for mask in blocks:
            jj = [j for j in range(d) if mask >> j & 1]
            w = x[~test][:, jj].mean(0)
            w = w / w.sum() if w.sum() else np.ones(len(jj)) / len(jj)
            out[np.ix_(test, jj)] = x[test][:, jj].sum(1)[:, None] * w
    return ((out - x) ** 2).sum(1).mean(), ((out - p) ** 2).sum(1).mean()


def fit3(c, s, k):
    D = old.exact_matrix(c, s)
    ans = {alg: old.fit(D, (alg, k))[0] for alg in ("medoids", "hierarchy")}
    x = old.counts(c, s) / c.sum(1, keepdims=True)
    ans["ward"] = cut_tree(linkage(x, method="ward"), n_clusters=[k]).ravel()
    return ans


def trial(sc, j, phase):
    dest = ROOT / f"out/{phase}/{sc:02}_{j:02}.csv"
    if dest.exists():
        return sc, j
    start = time.perf_counter()
    raw, p, z, info = generate(sc, j, phase)
    d = raw.shape[1]
    c, order = old.canonical(raw, [f"x{k + 1}" for k in range(d)])
    p = p[:, order]
    k = len(set(z)) if z is not None else 3
    atom = old.atom(d)
    gen = old.backmap(info, order)
    checked, short, _ = old.search(c)
    bank = checked if d <= 6 else short
    universe = (
        all_masks(d).copy()
        if d <= 5
        else {s for s in bank | set(extra(c)) | {gen} if 0 < old.coords(s, d) < d - 1}
    )
    if phase:
        fix = pd.read_csv(ROOT / "locked.csv", dtype={"s": str}).set_index("sc").loc[sc]
        universe.add(old.backmap(old.spec(fix.s), order))
    F = old.exact_matrix(c, atom)
    o = old.order_matrix(F)
    fv = pdist(p, "cityblock") / 2
    xs = [
        old.draw(c, 989000 + h * 100 + j0, m)
        for h, m in enumerate(["hyper", "multi"])
        for j0 in range(2)
    ]
    records = []
    for s in sorted(universe | {atom}):
        latent = np.column_stack(
            [p[:, [i for i in range(d) if mask >> i & 1]].sum(1) for mask in s]
        )
        v = fv - pdist(latent, "cityblock") / 2
        ls = fit3(c, s, k)
        noise = [fit3(x, s, k) for x in xs]
        obs, lat = estimates(c, p, s)
        for alg, y in ls.items():
            scores = [old.overlap(y, yn[alg])[0] for yn in noise]
            g = old.geometry(o, y, k, True)
            records.append(
                dict(
                    sc=sc,
                    rep=j,
                    phase=phase,
                    d=d,
                    k=k,
                    s=ext(s, order),
                    alg=alg,
                    dim=old.coords(s, d),
                    bank=s in bank,
                    known=s == gen,
                    full=s == atom,
                    ARI=old.overlap(z, y)[0] if z is not None else np.nan,
                    obs_mse=obs,
                    latent_mse=lat,
                    latent_loss=v.max(),
                    avg_loss=v.mean(),
                    H=np.mean(scores[:2]),
                    M=np.mean(scores[2:]),
                    sil=old.silhouette(F, y, k),
                    Q=g["q"],
                    C5=g["c5"],
                    C10=g["c10"],
                    C15=g["c15"],
                    C20=g["c20"],
                )
            )
    data = pd.DataFrame(records)
    data["seconds"] = time.perf_counter() - start
    write(dest, data)
    return sc, j


def lock():
    dfs = [
        pd.read_csv(f, dtype={"s": str}) for f in sorted((ROOT / "out/0").glob("*.csv"))
    ]
    ds = pd.concat(dfs)
    assert len(dfs) == len(SC) * 4
    locks = []
    for sc, g in ds.groupby("sc"):
        b = (
            g[g.full & g.alg.isin(["hierarchy", "medoids"])]
            .groupby("alg")
            .ARI.mean()
            .sort_values(ascending=False)
        )
        alg = b.index[0]
        v = (
            g[(g.alg == alg) & ~g.full]
            .groupby("s", as_index=False)
            .agg(n=("rep", "size"), ARI=("ARI", "mean"), loss=("latent_loss", "mean"))
        )
        v = v[v.n == 4].sort_values(["ARI", "loss", "s"], ascending=[False, True, True])
        locks.append(
            dict(sc=sc, alg=alg, s=v.iloc[0].s, dev_gain=v.iloc[0].ARI - b.iloc[0])
        )
    write(ROOT / "locked.csv", locks)
    (ROOT / "LOCK.sha256").write_text(
        sha256((ROOT / "locked.csv").read_bytes()).hexdigest() + "  locked.csv\n"
    )


if __name__ == "__main__":
    stage = int(sys.argv[1])
    runjobs(
        trial,
        [(s, j, stage) for s in range(len(SC)) for j in range(4 if stage == 0 else 20)],
    )
    if not stage:
        lock()
