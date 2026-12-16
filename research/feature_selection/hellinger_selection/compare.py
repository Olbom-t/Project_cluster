"""Cross over the same block profiles, matching the native leaf count on the hierarchy side only."""

from experiment import *


def changes(D, y, z):
    n = len(y)
    idx = np.arange(n)
    fold = np.zeros(n, dtype=int)
    delta = local(D, z, idx, fold, -1) - local(D, y, idx, fold, -1)
    harm = (delta > np.array([0.01, 0.02, 0.02]) + 1e-12).any(1)
    hard = (delta > 0.05 + 1e-12).any(1)
    conc = max(
        max(np.bincount(u[harm], minlength=u.max() + 1) / np.bincount(u))
        for u in (y, z)
    )
    iso = (D <= 0.10 + 1e-12).sum(1) == 1
    return dict(
        harm=int(harm.sum()),
        hard=int(hard.sum()),
        max_harm=delta.max(),
        concentration=conc,
        isolate=int(harm[iso].sum()),
        P1=not hard.any()
        and harm.mean() <= 0.05
        and conc <= 0.10
        and not harm[iso].any(),
    )


def config(i):
    path, x, names, a = inputs(i)
    df = pd.read_csv(path / "bank.csv")
    key = roles(df)
    picks = dict(
        full="FULL",
        auto=key["reselect"],
        signal=key["signal_fixed"],
        equal=key["equal_native"],
    )
    arch = a[a.practical]["mask"].iloc[0]
    return (path, x, names, a), picks, arch


def cross(i=7):
    (path, x, names, a), picks, arch = config(i)
    with np.load(path / "native.npz") as tree, np.load(path / "labels.npz") as old:
        alg = a.alg.iloc[0]
        k0 = int(a.k.iloc[0])
        d = x.shape[1]
        D = f.exact_matrix(x, f.atom(d))
        allrows = []
        labs = {}
        individual = {}

        def register(code, mask, y, ref, reference):
            s = spec(mask, d)
            g, margin, covered = stats(D, y, True)
            harm = changes(D, ref, y) if not np.array_equal(ref, y) else {}
            labs[code] = y
            individual[code + "_a"] = margin
            individual[code + "_c"] = covered
            allrows.append(
                dict(
                    arm=code,
                    mask=mask,
                    dim=len(s) - int(sum(s) == 2**d - 1),
                    blocks=show(s, d),
                    reference=reference,
                    **g,
                    **harm,
                )
            )
            if mask in old and code.startswith("base") and g["k"] == k0:
                q0 = a[a["mask"] == mask].iloc[0]
                np.testing.assert_allclose(
                    [g[t] for t in ["q", "worst", "sil", "c10"]],
                    q0[["q", "worst", "sil", "c10"]].to_numpy(float),
                    atol=1e-10,
                )
            return g["k"]

        register("base_full", "FULL", old["FULL"], old["FULL"], "base_full")
        register("base_a18", arch, old[arch], old["FULL"], "base_full")
        ks = {k0}
        for tag, mask in picks.items():
            k = register("tree_" + tag, mask, tree[mask], tree["FULL"], "tree_full")
            ks.add(k)
        assert np.array_equal(fit(x)[0], tree["FULL"])
        for tag, mask in picks.items():
            W = D if mask == "FULL" else f.exact_matrix(x, spec(mask, d))
            if mask != "FULL":
                np.testing.assert_allclose(
                    np.max(D - W), loss(x, spec(mask, d)), atol=1e-12
                )
            use = sorted(
                ks if tag != "equal" else {k0, int(labs["tree_full"].max() + 1)}
            )
            for (_, k), (y, _) in f.fit_grid(W, use, [alg]):
                if k == k0 and mask == "FULL":
                    np.testing.assert_array_equal(y, old["FULL"])
                    continue
                if k == k0 and mask in old:
                    np.testing.assert_array_equal(old[mask], y)
                ref = "base_full" if k == k0 else f"{alg}{k}_full"
                register(
                    f"{alg}{k}_{tag}", mask, y, labs[ref] if tag != "full" else y, ref
                )
        df = pd.DataFrame(allrows)
        df.to_csv(path / "comparison.csv", index=False)
        np.savez_compressed(path / "outcomes.npz", **labs, **individual)
        print(
            df[
                [
                    "arm",
                    "k",
                    "dim",
                    "q",
                    "worst",
                    "sil",
                    "unjustified",
                    "margin",
                    "c10",
                    "c15",
                    "c20",
                    "harm",
                    "hard",
                    "P1",
                ]
            ]
            .round(4)
            .to_string(index=False),
            flush=True,
        )


def fixeddraw(i, h, j):
    (path, x, names, a), picks, arch = config(i)
    seed = 1636000000 + 10000 * i + 10 * h + j
    raw = f.data_draw(x, names, seed, MODELS[h])
    alg = a.alg.iloc[0]
    k0 = int(a.k.iloc[0])
    d = x.shape[1]
    D = f.exact_matrix(raw, f.atom(d))
    rows = []
    with np.load(path / "outcomes.npz") as out:
        kf = int(out["tree_full"].max() + 1)
        kr = int(out["tree_auto"].max() + 1)
        for tag, mask in dict(**picks, a18=arch).items():
            W = D if mask == "FULL" else f.exact_matrix(raw, spec(mask, d))
            use = sorted({kf, kr, k0} if tag != "equal" else {kf, k0})
            if tag == "a18":
                use = [k0]
            for (_, k), (y, _) in f.fit_grid(W, use, [alg]):
                code = "base_full" if k == k0 and tag == "full" else f"{alg}{k}_{tag}"
                if tag == "a18":
                    code = "base_a18"
                ari, J, _ = f.chance(out[code], y, 114500 + j)
                if out[code + "_c"].any():
                    np.save(path / f"peer_{code}_{h}{j}.npy", J)
                rows.append(
                    dict(
                        arm=code, model=MODELS[h], rep=j, seed=seed, ari=ari, J=J.mean()
                    )
                )
    return rows


def fixed(i=7):
    from concurrent.futures import ProcessPoolExecutor

    path = ROOT / str(i)
    with ProcessPoolExecutor(2) as ex:
        jobs = [ex.submit(fixeddraw, i, h, j) for h in range(2) for j in range(4)]
        pd.DataFrame([r for job in jobs for r in job.result()]).to_csv(
            path / "matched.csv", index=False
        )


if __name__ == "__main__":
    cross()
    fixed()
