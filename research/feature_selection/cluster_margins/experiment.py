from margin_rule import (
    HERE,
    AREA,
    IDS,
    old,
    pd,
    np,
    src,
    real_dir,
    dimension,
    margins,
    collisions,
    screen,
    simple,
)
from structure12 import evaluate, evaluate_outer, setting, key, chance
from scipy.stats import t
from concurrent.futures import ProcessPoolExecutor
import sys

FILES = (*IDS, 101, 102)
OUT = HERE / "results"


def data(i):
    if i in IDS:
        return src(i)[:3] + (None,)
    rng = np.random.default_rng(481021 + (i == 102))
    z = rng.permutation(np.arange(96) % (2 if i == 101 else 4))
    if i == 101:
        u = rng.uniform(-0.041, 0.041, len(z))
        p = np.column_stack(
            [
                np.where(z == 0, 0.67, 0.15),
                np.where(z == 0, 0.15, 0.67),
                0.09 + u,
                0.09 - u,
            ]
        )
    else:
        p = np.full((len(z), 4), 0.06)
        p[np.arange(len(z)), z] = 0.82
    c = np.stack([rng.multinomial(6000, row) for row in p])
    return (
        pd.DataFrame({"source_line": np.arange(96) + 1, "uik": np.arange(96) + 1}),
        c,
        ["x1", "x2", "x3", "x4"],
        z,
    )


def noninferiority(c, bref, ybase, s, cfg, ynew):
    delta = [[], []]
    scores = [[], []]
    prev = 0
    bits = old.atom(c.shape[1])
    for R in (12, 32, 96):
        for h, model in enumerate(("hyper", "multi")):
            for j in range(prev, R):
                x = old.draw(c, 6321800 + 100000 * h + j, model)
                values = []
                for mask, ident, y in [(bits, bref, ybase), (s, cfg, ynew)]:
                    z = old.fit(old.exact_matrix(x, mask), ident)[0]
                    ar, p, _ = old.overlap(y, z)
                    values.append(np.array([ar, np.nan_to_num(p).mean()]))
                delta[h].append(values[1] - values[0])
                scores[h].append(values[1][0])
        status, lo, hi, gain = old.status(np.array(delta), 4, R)
        prev = R
        if status != "uncertain":
            break
    H, M = np.mean(scores, axis=1)
    return dict(
        test=status,
        R=R,
        H=H,
        M=M,
        lowest_lower=lo.min(),
        gain=bool(gain),
        accept=bool(status == "NI" and H >= 0.5 and M > 0),
    )


def run(job):
    i, model, j = job
    path = OUT / str(i)
    path.mkdir(parents=True, exist_ok=True)
    tag = f"{model}_{j:02}" if model else "native"
    dest = path / (tag + ".csv")
    if dest.exists():
        return
    f, raw, names, truth = data(i)
    n, d = raw.shape
    c, order = old.canonical(raw, names)
    if model:
        seed = 8121000 + i * 1000 + j + 100000 * (model == "multi")
        x = old.draw(c, seed, model)[:, np.argsort(order)]
        c, order = old.canonical(x, names)

    def name(s):
        return old.name(old.remap(s, order))

    bits = old.atom(d)
    F = old.exact_matrix(c, bits)
    if i in IDS:
        directory = real_dir(i)
        if model:
            r = (
                pd.read_csv(directory / f"outer/{i:02}_{model}_{j:02}.csv")
                .query("mode=='joint'")
                .iloc[0]
            )
        else:
            r = (
                pd.read_csv(directory / f"decisions/{i:02}.csv")
                .query("mode=='default'")
                .iloc[0]
            )
        cfg = (r.alg, int(r.k))
        y = old.fit(F, cfg)[0]
        if not model:
            archive = pd.read_csv(directory / f"labels/{i:02}.csv")
            assert np.array_equal(
                f.source_line, archive.source_line
            ) and np.array_equal(y + 1, archive.full)
    else:
        grid, labs = evaluate(c)
        cfg = key(setting(grid)[0])
        y = labs[cfg]
    ref = old.geometry(old.order_matrix(F), y, cfg[1], True)
    ref["sil"] = old.silhouette(F, y, cfg[1])
    mf = margins(F, y)
    core = mf > 0.02 + 1e-12
    nominees, log = screen(c, y)
    candidates = {s: [] for s in nominees}
    for s in nominees:
        candidates[s].append("CM1")
    if not model:
        for method, s in simple(c).items():
            candidates.setdefault(s, []).append(method)
        rows = [
            dict(
                mask=name(s),
                parent=name(v["parent"]),
                **{k: z for k, z in v.items() if k != "parent"},
                dim=dimension(s, d),
                nominated=s in nominees,
            )
            for s, v in log.items()
        ]
        pd.DataFrame(rows).to_csv(path / "screen.csv", index=False)
    base = {k: ref[k] for k in ("q", "c10", "sil", "bigq", "worst")}
    rows = [
        dict(
            mask=name(bits),
            method="full",
            alg=cfg[0],
            k=cfg[1],
            dim=d - 1,
            accept=True,
            test="baseline",
            n=n,
            **base,
            core=core.sum(),
            loss=0,
            ARI_base=1.0,
            truth_ARI=old.overlap(y, truth)[0] if truth is not None else np.nan,
        )
    ]
    labs_by_mask = {bits: y}
    for s, methods in candidates.items():
        W = old.exact_matrix(c, s)
        cross = collisions(F, W, y, core)
        row = dict(
            method="+".join(methods),
            mask=name(s),
            dim=dimension(s, d),
            accept=False,
            n=n,
            core=core.sum(),
            cross=cross,
        )
        if model and cross:
            rows.append(dict(**row, test="cross"))
            continue
        grid, labs = evaluate_outer(c, cfg, s) if n > 384 else evaluate(c, s)
        result = setting(grid)[0]
        ident = key(result)
        z = labs[ident]
        labs_by_mask[s] = z
        a = margins(F, z)
        b = margins(W, z)
        lost = core & ((a <= 1e-12) | (b <= 1e-12))
        falsepos = (b > 0.02 + 1e-12) & (a <= 1e-12)
        falseneg = (a > 0.02 + 1e-12) & (b <= 1e-12)
        upper = (
            result["q"]
            - ref["q"]
            + t.ppf(1 - 0.05 / 4, 7) * np.sqrt(7) * np.std(result["jq"] - ref["jq"])
        )
        checks = dict(
            coverage=result["c10"] >= 0.90 - 1e-12,
            relative_C=result["c10"] >= ref["c10"] - 0.02 - 1e-12,
            Q=upper <= old.v.eps(ref["q"]) + 1e-12,
            silhouette=result["sil"] >= ref["sil"] - 0.02 - 1e-12,
            largest=result["bigq"] <= ref["bigq"] + old.v.eps(ref["bigq"]) + 1e-12,
            worst_group=result["worst"]
            <= ref["worst"] + old.v.eps(ref["worst"]) + 1e-12,
            cross_pair=cross == 0,
            individual=not (lost | falsepos | falseneg).any(),
        )
        row.update(
            alg=ident[0],
            k=ident[1],
            **{k: result[k] for k in base},
            lost=int(lost.sum()),
            falsepos=falsepos.sum(),
            falseneg=falseneg.sum(),
            loss=np.max(F - W),
            upper_dQ=upper,
            ARI_base=old.overlap(y, z)[0],
            truth_ARI=old.overlap(truth, z)[0] if truth is not None else np.nan,
            failed=",".join(k for k, v in checks.items() if not v),
            test="screened",
        )
        if all(checks.values()):
            row.update(noninferiority(c, cfg, y, s, ident, z))
        rows.append(row)
    tab = pd.DataFrame(rows)

    def select(method):
        options = [
            s
            for s, mm in candidates.items()
            if method in mm and bool(tab.set_index("mask").loc[name(s), "accept"])
        ]
        return (
            min(
                options,
                key=lambda s: (
                    dimension(s, d),
                    tab.set_index("mask").loc[name(s), "q"],
                    s,
                ),
            )
            if options
            else bits
        )

    chosen = select("CM1")
    out = labs_by_mask[chosen]
    tab["selected"] = tab["mask"] == name(chosen)
    if model:
        orig = pd.read_csv(path / "labels.csv")
        ar, pe, _ = chance(orig.CM1.to_numpy() - 1, out, 91000 + j)
        ab, pb, _ = chance(orig.full.to_numpy() - 1, y, 91000 + j)
        tab["outer_ARI"] = ar
        tab["outer_J"] = pe.mean()
        tab["outer_base_ARI"] = ab
        tab["outer_base_J"] = pb.mean()
    else:
        labels = f.assign(full=y + 1, CM1=out + 1)
        for m in ["mass", "variance"]:
            labels[m] = labs_by_mask[select(m)] + 1
        labels.to_csv(path / "labels.csv", index=False)
    tab.to_csv(dest, index=False)


if __name__ == "__main__":
    if sys.argv[1] == "native":
        jobs = [(i, None, 0) for i in FILES]
    else:
        jobs = []
        for i in FILES:
            n = pd.read_csv(OUT / str(i) / "native.csv")
            reps = 2 if n.query("selected").iloc[0].method == "full" else 16
            jobs.extend((i, m, j) for j in range(reps) for m in ["hyper", "multi"])
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, jobs, chunksize=1))
