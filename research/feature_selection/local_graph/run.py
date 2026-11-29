from graph import *
from concurrent.futures import ProcessPoolExecutor, as_completed
import time

OUT = HERE / "results"


def table(i, tag, folder, rows):
    write(OUT / tag / folder / f"{i}.csv", rows)


def truth(c, p, z, s, y, by):
    if p is None:
        return {}
    v = np.column_stack(
        [p[:, [j for j in range(p.shape[1]) if b >> j & 1]].sum(1) for b in s]
    )
    tv = pdist(p, "cityblock") / 2
    vv = pdist(v, "cityblock") / 2
    ari = adjusted_rand_score(z, y) if z is not None else np.nan
    ab = adjusted_rand_score(z, by) if z is not None else np.nan
    return dict(
        latent_loss=(tv - vv).max(),
        true_ARI=ari,
        full_true_ARI=ab,
        harm=bool((tv - vv).max() > 0.02 + 1e-12 or ari < ab - 0.02),
    )


def trial(i, outer=-1):
    start = time.monotonic()
    tag = "native" if outer < 0 else f"outer{outer}"
    f, raw, ids, p, z = dataset(i)
    c, order = old.canonical(raw, ids)
    if outer >= 0:
        x = old.draw(c, 93000000 + i * 100 + outer, "hyper" if outer < 2 else "multi")
        raw = x[:, np.argsort(order)]
        c, order = old.canonical(raw, ids)
    atom = old.atom(len(ids))
    d = len(ids)
    ext = lambda s: old.name(old.remap(s, order))
    checked, short, _ = old.search(c)
    orig = checked if d <= 6 else short
    bank = (
        {s for s in orig if 0 < old.coords(s, d) < d - 1}
        | set(extra(c))
        | {tuple(x for x in atom if x != j) for j in atom}
    )
    best, controls, rows, eligible = screen(c, bank, order)
    hs = scales(len(c))
    K = max(hs)
    if outer < 0:
        table(i, tag, "screen", rows)
        # Feature operations use identical draws and the entire range of scales on the panel.
        a = c[old.panel(len(c), 144)]
        hh = scales(len(a))
        aa = fast(a, atom, max(hh))
        oprows = []
        rngdraw = [
            (m, r, old.draw(a, 94000000 + 100 * h + r, m))
            for h, m in enumerate(("hyper", "multi"))
            for r in range(3)
        ]
        baseJ = {
            (m, r): [jac(aa, fast_a, h).mean() for h in hh]
            for m, r, x in rngdraw
            for fast_a in [fast(x, atom, max(hh))]
        }
        for s in sorted(
            set(extra(c))
            | {tuple(x for x in atom if x != j) for j in atom}
            | {best, *controls.values(), atom}
        ):
            b = fast(a, s, max(hh))
            sp = spectrum(b, 10)
            for m, r, x in rngdraw:
                pert = fast(x, s, max(hh))
                for j, h in enumerate(hh):
                    oprows.append(
                        dict(
                            s=ext(s),
                            h=h,
                            model=m,
                            rep=r,
                            delta=jac(b, pert, h).mean() - baseJ[m, r][j],
                            lambda2=sp,
                        )
                    )
        table(i, tag, "effects", oprows)
    shape = True
    ni = True
    stability = []
    fullshape = []
    local = best
    if best != atom:
        F = pack(c, atom)
        B = pack(c, best)
        fullshape = [metrics(F, B, h) for h in hs]
        for row in fullshape:
            row["worst_source_line"] = f.iloc[row["worst_row"]].source_line
        shape = all(map(passes, fullshape))
        aa = F[1][:, :K].copy()
        bb = B[1][:, :K].copy()
        del F, B
    elif outer < 0:
        aa = bb = fast(c, atom, K)
    if (outer < 0 or best != atom) and (shape or outer < 0):
        for hmodel, m in enumerate(("hyper", "multi")):
            diffs = []
            for j in range(12):
                x = old.draw(c, 95000000 + 1000 * hmodel + j, m)
                a1 = fast(x, atom, K)
                b1 = fast(x, best, K) if best != atom else a1
                vals = []
                for h in hs:
                    v = jac(aa, a1, h).mean()
                    u = jac(bb, b1, h).mean() if best != atom else v
                    vals.append(u - v)
                    stability.append(
                        dict(model=m, rep=j, h=h, base_J=v, reduced_J=u, delta=u - v)
                    )
                diffs.append(vals)
            diffs = np.array(diffs)
            lo = diffs.mean(0) - t.ppf(0.975, 11) * diffs.std(0, ddof=1) / np.sqrt(12)
            ni = ni and bool(np.all(lo > -0.02))
        table(i, tag, "stability", stability)
    if fullshape:
        table(i, tag, "geometry", fullshape)
    if not (shape and ni):
        local = atom
    base_rows, labs = evaluate(c)
    ref = setting(base_rows)[0]
    by = labs[key(ref)]
    old.data = lambda code: (f, raw, ids)
    answers = []
    cache = {}

    def cluster(arm, ss, meta=None):
        if ss == [atom]:
            out = [
                dict(
                    mode=mode,
                    s=ext(atom),
                    dim=d - 1,
                    reduced=False,
                    alg=ref["alg"],
                    k=ref["k"],
                    q=ref["q"],
                    c10=ref["c10"],
                )
                for mode in ("fixed", "adaptive")
            ]
            yy = [by, by]
        elif tuple(ss) in cache:
            out, yy = cache[tuple(ss)]
        else:
            feat.OUT = study.OUT = OUT / tag / "cluster" / arm
            study.save("labels", f"{i:02}", f.assign(full=by + 1))
            feat.run(i, prepared=(ref, labs, ss, meta or []))
            out = pd.read_csv(
                feat.OUT / f"B_choices/{i:02}.csv", dtype={"s": str}
            ).to_dict("records")
            yy = [
                pd.read_csv(
                    feat.OUT / f"B_labels/{i:02}_{r['mode']}.csv"
                ).label.to_numpy()
                - 1
                for r in out
            ]
            cache[tuple(ss)] = (out, yy)
        for r, y in zip(out, yy):
            answers.append(
                dict(arm=arm, **r, **truth(raw, p, z, old.spec(r["s"]), y, by))
            )
            if arm == "local" and r["mode"] == "adaptive":
                table(i, tag, "labels", f.assign(label=y + 1, full=by + 1))

    cluster("local", [local])
    cluster("full", [atom])
    if outer < 0:
        for arm, s in controls.items():
            cluster(arm, [s])
        if i < 200:
            bfile = real_dir(i) / f"B_choices/{i:02}.csv"
            answers += (
                pd.read_csv(bfile, dtype={"s": str}).assign(arm="B0").to_dict("records")
            )
            am = (
                pd.read_csv(
                    HERE.parent / "v12_feature_trials/tables/Сводка 20.csv",
                    dtype={"состав A": str},
                )
                .set_index("ID")
                .loc[i, "состав A"]
            )
        else:
            ss, meta = feat.candidates(c, ref)
            cluster("B0", ss, meta)
            geo = old.Pipeline(raw, ids)
            am = old.name(geo.external(geo.run(assignments_only=True)["A"][0]))
        cluster("A", [old.backmap(old.spec(am), order)])
    for r in answers:
        r.update(
            file=i,
            nominee=ext(best),
            structural=ext(local),
            eligible=eligible,
            shape=shape,
            NI=ni,
            n=len(c),
            d=d,
            base_Q=ref["q"],
            base_C=ref["c10"],
            seconds=time.monotonic() - start,
        )
    table(i, tag, "summary", answers)
    return i, tag


if __name__ == "__main__":
    import sys

    phases = (
        [-1]
        if sys.argv[-1] == "native"
        else list(range(4))
        if sys.argv[-1] == "outer"
        else [-1, 0, 1, 2, 3]
    )
    with ProcessPoolExecutor(2) as pool:
        jobs = [
            pool.submit(trial, i, o)
            for o in phases
            for i in FILES
            if not (
                OUT / ("native" if o < 0 else f"outer{o}") / "summary" / f"{i}.csv"
            ).exists()
        ]
        for job in as_completed(jobs):
            print(job.result(), flush=True)
