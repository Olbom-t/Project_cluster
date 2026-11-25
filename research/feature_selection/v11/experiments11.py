from method11 import *
from independent import generate
from itertools import product
import json


def rows_for(tr, w, c, y, blocks, sec):
    rows = []
    for kind, key in w.items():
        g = tr.full(key)
        s = tr.external(key[0])
        obs = tr.obs(key[0])
        cfg = tr.conf[key]
        rows.append(
            dict(
                kind=kind,
                s=name(s),
                alg=key[1],
                k=key[2],
                q=g["q"],
                median=g["median"],
                q90=g["q90"],
                sil=g["sil"],
                big=g["big"],
                bigq=g["bigq"],
                **{v: g[v] for v in ("c5", "c10", "c15", "c20")},
                loss99=obs["loss99"],
                maxloss=obs["maxloss"],
                exact_distance=obs["exact"],
                class_suff=cfg["cluster"],
                stability=cfg["status"],
                gain=cfg["gain"],
                R=cfg["reps"],
                H=cfg["H"],
                M=cfg["M"],
                seconds=sec,
                **evaluation(s, y, g["y"], c.shape[1], blocks),
            )
        )
    return rows


def candidate_rows(tr):
    rows = []
    for s, g in sorted(tr.gs.items()):
        for j, mode in enumerate(("fixed", "adaptive")):
            row = dict(mode=mode, s=name(tr.external(s)), dim=coords(s, tr.d), **g)
            if s not in tr.arms:
                row.update(cluster="not_evaluated", status="not_evaluated")
                rows.append(row)
                continue
            r = tr.arms[s][j]
            key = rowkey(r)
            row.update(
                alg=r["alg"],
                k=r["k"],
                panel_H=r["H"],
                panel_M=r["M"],
                nominated=s in tr.locked,
            )
            if key in tr.conf:
                gg = tr.full(key)
                row.update(
                    **tr.conf[key],
                    **{
                        x: gg[x]
                        for x in (
                            "q",
                            "c5",
                            "c10",
                            "c15",
                            "c20",
                            "sil",
                            "big",
                            "bigq",
                            "worst",
                        )
                    },
                )
            else:
                row.update(cluster="not_evaluated", status="not_evaluated")
            rows.append(row)
    return rows


def original_rows(c, y, b):
    start = perf_counter()
    prior = old_run(c, export_curve=False)
    a9 = perf_counter() - start
    start = perf_counter()
    tr = Trial(c)
    _, win, _, _ = tr.run()
    a10 = perf_counter() - start
    p = stage_a.shares(c)
    o = ordered(p)
    rows = []
    for version, mode in product((9, 10), ("geometry", "cluster")):
        if version == 9:
            r = (
                prior["decisions"]
                .query("mode=='adaptive' and direction==@mode and strict==False")
                .iloc[0]
            )
            s, alg, k = r.s, r.alg, int(r.k)
        else:
            s, alg, k = rowkey(win["adaptive", mode])
        z = fit(dist(project(p, s)), (alg, k))[0]
        g = geometry(o, z, k)
        rows.append(
            dict(
                kind=f"v{version}_{mode}",
                s=name(s),
                alg=alg,
                k=k,
                seconds=a9 if version == 9 else a10,
                q=g["q"],
                c10=g["c10"],
                **evaluation(s, y, z, c.shape[1], b),
            )
        )
    return rows


def repeat_diag(c, rows):
    canon, order = canonical(c, [str(i) for i in range(c.shape[1])])
    inv = np.argsort(order)
    unique = {(str(r["s"]), r["alg"], r["k"], r["kind"].startswith("v")) for r in rows}

    def labels(a, k):
        s, alg, kk, archive = k
        mat = (
            dist(project(stage_a.shares(a[:, inv]), spec(s)))
            if archive
            else exact_matrix(a, backmap(spec(s), order))
        )
        return fit(mat, (alg, kk))[0]

    y = {k: labels(canon, k) for k in unique}
    for frac in (0.70, 0.95):
        for h, m in enumerate(v.MODELS):
            scores = {k: [] for k in unique}
            for j in range(8):
                a = draw(canon, 59270401 + 1000 * h + j, m, frac)
                for k in unique:
                    scores[k].append(overlap(y[k], labels(a, k))[0])
            for r in rows:
                k = str(r["s"]), r["alg"], r["k"], r["kind"].startswith("v")
                r[f"ARI_{int(100 * frac)}_{m}"] = np.mean(scores[k])


def one_syn(sc, i):
    key = dataset_key(sc, i)
    c, y, b = generate(sc, i)
    ids = [str(j) for j in range(c.shape[1])]
    tic = perf_counter()
    tr = Pipeline(c, ids)
    w = tr.run()
    duration = perf_counter() - tic
    rows = rows_for(tr, w, c, y, b, duration)
    rows += original_rows(c, y, b)
    repeat_diag(c, rows)
    for r in rows:
        r.update(
            sc=sc,
            rep=i,
            ballots_min=c.sum(1).min(),
            ballots_mean=c.sum(1).mean(),
            tier=i % 3,
            d=c.shape[1],
            blocks=len(b),
        )
    save("new", key, rows)
    save("new_candidates", key, candidate_rows(tr))
    if i < 3:
        for tag, fraction, perm in [
            ("permuted", 0.95, np.random.default_rng(821 + i).permutation(c.shape[1])),
            ("intensity70", 0.7, np.arange(c.shape[1])),
        ]:
            other = Pipeline(c[:, perm], [ids[j] for j in perm], fraction=fraction)
            ow = other.run()
            out = []
            for mode, kk in ow.items():
                so = remap(other.external(kk[0]), perm)
                s0 = tr.external(w[mode][0])
                zz = other.full(kk)["y"]
                z0 = tr.full(w[mode])["y"]
                same = so == s0 and kk[1:] == w[mode][1:] and np.array_equal(zz, z0)
                if tag == "permuted":
                    assert same
                out.append(
                    dict(
                        kind=mode,
                        s=name(so),
                        k=kk[2],
                        alg=kk[1],
                        same=same,
                        ari=overlap(zz, z0)[0],
                        **evaluation(so, y, zz, c.shape[1], b),
                    )
                )
            save(tag, key, out)
    print("syn", key, flush=True)


def eligible():
    d = pd.concat(pd.read_csv(p) for p in (OUT / "new").glob("*.csv"))
    good = d[(d.kind == "A") & d.sc.isin([1, 2])]
    return (
        len(d[d.kind == "A"]) == 96
        and len(good) == 24
        and good.exact.astype(bool).all()
        and good.latent.mean() >= 0.95
    )


def real(key):
    if not eligible():
        raise RuntimeError("Frozen independent synthetic gate not met")
    f, c, ids = data(key)
    tic = perf_counter()
    tr = Pipeline(c, ids)
    w = tr.run()
    duration = perf_counter() - tic
    out = rows_for(tr, w, c, None, [], duration)
    save("historical", key, out)
    save("historical_candidates", key, candidate_rows(tr))
    labels = f[["uik", "source_line"]].copy()
    group = []
    for mode, kk in w.items():
        g = tr.full(kk)
        labels[mode] = g["y"] + 1
        for j, (n, q, u) in enumerate(g["groups"]):
            group.append(dict(kind=mode, id=j + 1, n=int(n), q=q, upper=u))
    save("labels", key, labels)
    save("groups", key, group)
    gg = []
    for r in tr.grid(tr.bits):
        k = rowkey(r)
        g = tr.full(k)
        gg.append(
            dict(
                k=k[2],
                alg=k[1],
                main=k == w["base"],
                **{
                    x: r[x]
                    for x in ("H", "M", "smallJ_H", "smallJ_M", "largeJ_H", "largeJ_M")
                },
                **{
                    x: g[x]
                    for x in ("q", "big", "bigq", "sil", "c5", "c10", "c15", "c20")
                },
            )
        )
    save("real_grid", key, gg)
    # Full column relabelling leaves the canonical input and all random streams identical.
    perm = np.random.default_rng(9827).permutation(c.shape[1])
    ca, order = canonical(c[:, perm], [ids[j] for j in perm])
    assert np.array_equal(ca, tr.c) and all(
        remap(remap(kk[0], order), perm) == tr.external(kk[0]) for kk in w.values()
    )
    pd.DataFrame(dict(j=np.arange(c.shape[1]) + 1, feature=ids)).to_csv(
        OUT / "historical" / (key + ".features"), index=False
    )
    print("real", key, duration, flush=True)


if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    for arg in args:
        if mode == "syn":
            one_syn(*map(int, arg.split("_")))
        else:
            real(arg)
