from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, time
from engine_tv import Tree, select, group, bound, GRID, LEVELS, crit, np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "type_definition"))
from td1_runs import src, DEV, old, real_dir, pd, write, read
from structure12 import chance


def full_metrics(D, y, fold):
    parts = [
        group(D, np.flatnonzero(y == h), fold)
        if np.sum(y == h) > 1
        else (np.empty(0), np.nan, np.nan)
        for h in range(y.max() + 1)
    ]
    sz = np.bincount(y)
    q = np.quantile(np.concatenate([x[0] for x in parts]), 0.95)
    upper = np.array([v[1] + crit(len(sz)) * v[2] for v in parts])
    return q, sz[upper <= 0.1 + 1e-12].sum() / len(y)


def run(job):
    i, m, j = job
    path = HERE / "out" / f"{i:02}"
    name = "native" if not m else f"{m}_{j:02}"
    dest = path / (name + ".csv")
    if dest.exists():
        return
    start = time.perf_counter()
    f, raw, ids, _, _ = src(i)
    c, order = old.canonical(raw, ids)
    if m:
        c = old.draw(c, 8121000 + i * 1000 + j + 100000 * (m == "multi"), m)
        c, suborder = old.canonical(c, [ids[a] for a in order])
        order = [order[a] for a in suborder]
    p = c[:, np.argsort(order)] / c.sum(1, keepdims=True)
    D = old.exact_matrix(c, old.atom(len(ids)))
    tree = Tree(p, D)
    rows = []
    labels = {}
    nodes = {}
    curves = []
    for k in GRID:
        if k > tree.capacity:
            continue
        for arm in ["C", "Q"]:
            y, vs = tree.cut(k, arm)
            labels[arm, k] = y
            nodes[arm, k] = vs
            rows.append(dict(arm=arm, **tree.metrics(vs)))
        if not m:
            for lev in (5, 10, 15, 20):
                y, vs = tree.cut(k, str(lev))
                a = np.array(vs)
                covered = tree.sizes[a][
                    tree.q[a] + crit(k) * tree.se[a] <= lev / 100 + 1e-12
                ].sum() / len(y)
                curves.append(
                    dict(
                        k=k,
                        level=lev,
                        tree_max=covered,
                        global_upper=bound(D, lev / 100, k),
                    )
                )
    picks = select(rows)
    pr = picks["joint"]
    tag = pr["arm"], pr["k"]
    y = labels[tag]
    base = real_dir(i)
    prefix = dict(file=i, model=m or "native", rep=j)
    if not m:
        np.savez_compressed(
            path_create(path) / "solutions.npz",
            **{a + str(k): v for (a, k), v in labels.items()},
        )
        ref = read(base / f"decisions/{i:02}.csv").query("mode=='default'").iloc[0]
        by = read(base / f"labels/{i:02}.csv").full.to_numpy() - 1
        assert len(by) == len(y)
        matched = next(
            (r for r in rows if r["k"] == ref.k and r["arm"] == pr["arm"]), {}
        )
        out = dict(
            **prefix,
            **pr,
            n=len(y),
            d=len(ids),
            capacity=tree.capacity,
            sil=old.silhouette(D, y, pr["k"]),
            base_k=ref.k,
            base_q=ref.q,
            base_c10=ref.c10,
            base_sil=ref.sil,
            matched_q=matched.get("q"),
            matched_c10=matched.get("c10"),
            ARI_base=old.overlap(y, by)[0],
        )
        write(
            path / "labels.csv",
            f[["source_line", "uik"]].assign(file=i, candidate=y + 1, baseline=by + 1),
        )
        write(path / "grid.csv", rows)
        write(path / "bounds.csv", curves)
        write(
            path / "groups.csv",
            [
                dict(
                    group=h + 1,
                    n=len(tree.ix[v]),
                    q=tree.q[v],
                    upper=tree.q[v] + crit(len(nodes[tag])) * tree.se[v],
                )
                for h, v in enumerate(nodes[tag])
            ],
        )
    else:
        ref = read(path / "native.csv").iloc[0]
        fixed = ref.arm, int(ref.k)
        original = np.load(path / "solutions.npz")
        orig = original[fixed[0] + str(fixed[1])]
        arc = read(base / f"outer/{i:02}_{m}_{j:02}.csv").query("mode=='joint'").iloc[0]
        by = old.fit(D, (arc.alg, int(arc.k)))[0]
        bq, bc = full_metrics(D, by, tree.fold)
        var = []
        peers = {}
        gr = []
        for mode, ident in [
            ("fixed", fixed),
            ("k_only", (fixed[0], picks[fixed[0]]["k"])),
            ("joint", tag),
        ]:
            yy = labels[ident]
            ar, adjust, gj = chance(orig, yy, 91000 + j)
            _, rawj, _ = old.overlap(orig, yy)
            peers[mode] = adjust.astype("float32")
            gr.extend(dict(mode=mode, group=h + 1, J=v) for h, v in enumerate(gj))
            var.append(
                dict(
                    mode=mode,
                    ari=ar,
                    peer=adjust.mean(),
                    weak=(adjust < 0.5).mean(),
                    raw_J=np.nanmean(rawj),
                    arm=ident[0],
                    k=ident[1],
                    base_ari=arc.ari,
                    base_peer=arc.peer,
                    q=pr["q"]
                    if mode == "joint"
                    else next(r["q"] for r in rows if (r["arm"], r["k"]) == ident),
                    c10=next(r["c10"] for r in rows if (r["arm"], r["k"]) == ident),
                    base_q=bq,
                    base_c10=bc,
                )
            )
        write(path / (name + "_group.csv"), gr)
        np.savez_compressed(path / (name + "_peer.npz"), **peers)
        for r in rows:
            a, k = r["arm"], r["k"]
            r["ARI"] = old.overlap(original[a + str(k)], labels[a, k])[0]
        write(path / (name + "_grid.csv"), rows)
        out = var
    timing = time.perf_counter() - start
    write(
        dest,
        [dict(**r, **prefix, seconds=timing) for r in out]
        if m
        else [dict(out, seconds=timing)],
    )


def path_create(path):
    path.mkdir(exist_ok=True, parents=True)
    return path


if __name__ == "__main__":
    jobs = (
        [(i, None, 0) for i in DEV]
        if sys.argv[1] == "native"
        else [(i, m, j) for j in range(16) for m in ("hyper", "multi") for i in DEV]
    )
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, jobs))
