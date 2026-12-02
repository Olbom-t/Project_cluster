from expand import (
    HERE,
    AREA,
    cm,
    old,
    np,
    pd,
    dimension,
    margins,
    search,
    assignments,
    witness,
    coarser,
    screen,
    family_size,
)
from structure12 import evaluate, evaluate_outer, setting, key, chance
from scipy.stats import t
from concurrent.futures import ProcessPoolExecutor
import sys

FILES = (*cm.IDS, 201, 202)
OUT = HERE / "results"


def data(i):
    if i in cm.IDS:
        return cm.data(i)
    rng = np.random.default_rng(541000 + i)
    z = rng.permutation(np.arange(96) % (2 if i == 201 else 4))
    if i == 201:
        u = rng.uniform(-0.027, 0.027, len(z))
        u[::11] = rng.choice([-0.084, 0.084], size=len(u[::11]))
        p = np.column_stack(
            [
                np.where(z == 0, 0.65, 0.15),
                np.where(z == 0, 0.15, 0.65),
                0.10 + u,
                0.10 - u,
            ]
        )
    else:
        p = np.full((96, 4), 0.065)
        p[np.arange(96), z] = 0.805
        u = rng.uniform(-0.012, 0.012, 96)
        p[:, 0] += u
        p[:, 1] -= u
    c = np.stack([rng.multinomial(6000, row) for row in p])
    return (
        pd.DataFrame({"source_line": np.arange(96) + 1, "uik": np.arange(96) + 1}),
        c,
        ["x1", "x2", "x3", "x4"],
        z,
    )


def confirm(c, cfg, y, configs, M):
    """Reuse the full fit across masks on every paired draw."""
    bits = old.atom(c.shape[1])
    active = set(configs)
    history = {s: [[], []] for s in active}
    out = {}
    prev = 0
    for R in [12, 32, 96]:
        if not active:
            break
        for h, model in enumerate(["hyper", "multi"]):
            for j in range(prev, R):
                x = old.draw(c, 6321800 + 100000 * h + j, model)
                yy = old.fit(old.exact_matrix(x, bits), cfg)[0]
                ar, peer, _ = old.overlap(y, yy)
                base = [ar, np.nan_to_num(peer).mean()]
                for s in active:
                    ident, z = configs[s]
                    zz = old.fit(old.exact_matrix(x, s), ident)[0]
                    ar, p, _ = old.overlap(z, zz)
                    history[s][h].append([ar, np.nan_to_num(p).mean(), *base])
        for s in list(active):
            series = np.array(history[s])
            delta = series[:, :, :2] - series[:, :, 2:]
            status, lo, hi, gain = old.status(delta, M, R)
            H, V = series[:, :, 0].mean(1)
            out[s] = dict(
                test=status,
                R=R,
                H=H,
                M_ARI=V,
                lower=lo.min(),
                accepted=status == "NI" and H >= 0.5 and V > 0,
            )
            if status != "uncertain":
                active.remove(s)
        prev = R
    return out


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
        x = old.draw(c, 8121000 + i * 1000 + j + 100000 * (model == "multi"), model)[
            :, np.argsort(order)
        ]
        c, order = old.canonical(x, names)

    def name(s):
        return old.name(old.remap(s, order))

    bits = old.atom(d)
    F = old.exact_matrix(c, bits)
    prior_metrics = {}
    if i in cm.IDS:
        refdir = cm.real_dir(i)
        if model:
            r = (
                pd.read_csv(refdir / f"outer/{i:02}_{model}_{j:02}.csv")
                .query("mode=='joint'")
                .iloc[0]
            )
        else:
            r = (
                pd.read_csv(refdir / f"decisions/{i:02}.csv")
                .query("mode=='default'")
                .iloc[0]
            )
        cfg = (r.alg, int(r.k))
        y = old.fit(F, cfg)[0]
        oldpath = cm.OUT / str(i) / (tag + ".csv")
        if oldpath.exists():
            arc = pd.read_csv(oldpath, dtype={"mask": str})
            prior_metrics = {
                row["mask"]: (row.alg, int(row.k))
                for _, row in arc.dropna(subset=["alg"]).iterrows()
            }
        if not model:
            assert np.array_equal(
                pd.read_csv(refdir / f"labels/{i:02}.csv").full, y + 1
            )
    else:
        grid, labs = evaluate(c)
        cfg = key(setting(grid)[0])
        y = labs[cfg]
    if not model and i in cm.IDS:
        prior = [
            old.backmap(old.spec(s), order)
            for s in arc[arc.method.str.contains("CM1")]["mask"]
        ]
    else:
        prior = screen(c, y)[0]
    pairs = old.order_matrix(F)
    ref = old.geometry(pairs, y, cfg[1], True)
    sil = old.silhouette(F, y, cfg[1])
    m = margins(F, y)
    core = m > 0.02 + 1e-12
    log, nom = search(c, F, y, core, prior)
    mult = max(4, len(log))
    fits = {}
    good = {}
    metrics = {}
    restored_rows = []
    more = []
    for s in sorted(nom, key=lambda s: (-len(s), s)):
        inherited = next(((v, p) for v, p in more if coarser(v, s)), None)
        if inherited:
            v, p = inherited
            log[s].update(status="descendant", ancestor=v, witness=p)
            continue
        W = old.exact_matrix(c, s)
        a, b = witness(F, W, y, core)
        if a >= 0:
            log[s].update(status="witness", witness=(a, b))
            more.append((s, (a, b)))
            continue
        if name(s) in prior_metrics:
            ident = prior_metrics[name(s)]
            z = old.fit(W, ident)[0]
            rr = old.geometry(pairs, z, ident[1], True)
            rr["sil"] = old.silhouette(F, z, ident[1])
        else:
            grid, labs = evaluate_outer(c, cfg, s) if n > 384 else evaluate(c, s)
            rr = setting(grid)[0]
            ident = key(rr)
            z = labs[ident]
        upper = (
            rr["q"]
            - ref["q"]
            + t.ppf(1 - 0.05 / mult, 7) * np.sqrt(7) * np.std(rr["jq"] - ref["jq"])
        )
        bad, restored = assignments(F, W, y, z, m)
        checks = {
            "individual": bad == len(restored),
            "cover_NI": rr["c10"] >= ref["c10"] - 0.02 - 1e-12,
            "silhouette": rr["sil"] >= sil - 0.02 - 1e-12,
            "Q_bound": upper <= old.v.eps(ref["q"]) + 1e-12,
            "largest": rr["bigq"] <= ref["bigq"] + old.v.eps(ref["bigq"]) + 1e-12,
            "worst": rr["worst"] <= ref["worst"] + old.v.eps(ref["worst"]) + 1e-12,
        }
        absolute = rr["c10"] >= 0.90 - 1e-12
        qpath = ref["q"] - rr["q"] >= 0.01 - 1e-12 and upper < 0
        cpath = (
            rr["c10"] - ref["c10"] >= 0.05 - 1e-12
            and rr["q"] - ref["q"] <= 0.01 + 1e-12
        )
        checks["quality_path"] = absolute or qpath or cpath
        row = dict(
            mask=name(s),
            dim=dimension(s, d),
            alg=ident[0],
            k=ident[1],
            q=rr["q"],
            c10=rr["c10"],
            sil=rr["sil"],
            upper=upper,
            bigq=rr["bigq"],
            worst=rr["worst"],
            absolute=absolute,
            qpath=qpath,
            cpath=cpath,
            old_bad=bad,
            rescued=len(restored),
            ARI_base=old.overlap(y, z)[0],
            failed=",".join(k for k, v in checks.items() if not v),
            accepted=False,
            test="shape",
            truth=old.overlap(truth, z)[0] if truth is not None else np.nan,
        )
        metrics[s] = row
        log[s]["status"] = "fitted"
        if not model:
            restored_rows.extend(
                dict(mask=name(s), source_line=f.source_line.iloc[k]) for k in restored
            )
        if all(checks.values()):
            good[s] = (ident, z)
    for s, r in confirm(c, cfg, y, good, mult).items():
        metrics[s].update(r)
    accepted = [s for s, r in metrics.items() if r["accepted"]]
    win = (
        min(accepted, key=lambda s: (dimension(s, d), metrics[s]["q"], s))
        if accepted
        else bits
    )
    z = good[win][1] if accepted else y
    metrics[bits] = dict(
        mask=name(bits),
        dim=d - 1,
        alg=cfg[0],
        k=cfg[1],
        q=ref["q"],
        c10=ref["c10"],
        sil=sil,
        absolute=ref["c10"] >= 0.9 - 1e-12,
        accepted=True,
        test="baseline",
        truth=old.overlap(truth, y)[0] if truth is not None else np.nan,
    )
    for s, r in metrics.items():
        r["chosen"] = s == win
        r["file"] = i
    if not model:
        # Extend known global certificates to any pending budget states.
        for s, v in log.items():
            if v["status"] == "budget":
                for parent, p in more:
                    if coarser(parent, s):
                        v.update(status="descendant", ancestor=parent, witness=p)
                        break
        logs = []
        for s, v in log.items():
            p = v.get("witness")
            par = v.get("ancestor")
            logs.append(
                dict(
                    mask=name(s),
                    dim=dimension(s, d),
                    status=v["status"],
                    parent=name(par) if par else None,
                    line_i=f.source_line.iloc[p[0]] if p else None,
                    line_j=f.source_line.iloc[p[1]] if p else None,
                    panel_lost=v.get("lost_panel"),
                    panel_drop=v.get("drop_panel"),
                )
            )
        pd.DataFrame(logs).to_csv(path / "coverage.csv", index=False)
        pd.DataFrame(restored_rows, columns=["mask", "source_line"]).to_csv(
            path / "rescued.csv", index=False
        )
        f.assign(full=y + 1, provisional=z + 1).to_csv(path / "labels.csv", index=False)
    else:
        orig = pd.read_csv(path / "labels.csv")
        ar, pe, _ = chance(orig.provisional.to_numpy() - 1, z, 91000 + j)
        ab, pb, _ = chance(orig.full.to_numpy() - 1, y, 91000 + j)
        metrics[win].update(ARI=ar, J=pe.mean(), base_ARI=ab, base_J=pb.mean())
    pd.DataFrame(list(metrics.values())).to_csv(dest, index=False)


if __name__ == "__main__":
    jobs = []
    for i in FILES:
        if sys.argv[1] == "native":
            jobs.append((i, None, 0))
            continue
        native = pd.read_csv(OUT / str(i) / "native.csv")
        R = 2 if native[native.chosen].iloc[0].test == "baseline" else 16
        jobs.extend((i, m, j) for j in range(R) for m in ["hyper", "multi"])
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, jobs, chunksize=1))
