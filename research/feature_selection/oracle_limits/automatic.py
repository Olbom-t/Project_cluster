from oracle import *
from tempfile import TemporaryDirectory


def local_check(c, nom):
    atom = old.atom(c.shape[1])
    if nom == atom:
        return atom
    # All synthetic files fit inside the screen panel.
    A = pack(c, atom)
    B = pack(c, nom)
    hs = scales(len(c))
    if not all(passes(metrics(A, B, h)) for h in hs):
        return atom
    from scipy.stats import t

    for mi, m in enumerate(["hyper", "multi"]):
        vals = []
        for j in range(12):
            x = old.draw(c, 95000000 + 1000 * mi + j, m)
            u = fast(x, atom, max(hs))
            v = fast(x, nom, max(hs))
            vals.append([jac(B[1], v, h).mean() - jac(A[1], u, h).mean() for h in hs])
        vals = np.asarray(vals)
        if np.any(
            vals.mean(0) - t.ppf(0.975, 11) * vals.std(0, ddof=1) / np.sqrt(12) <= -0.02
        ):
            return atom
    return nom


def evaluate_set(i, f, raw, ids, c, order, ref, labels, ss, dest):
    atom = old.atom(len(ids))
    by = labels[key(ref)]
    if ss == [atom] or not ss:
        return [
            dict(
                mode=m,
                s=ext(atom, order),
                dim=len(ids) - 1,
                reduced=False,
                alg=ref["alg"],
                k=ref["k"],
                q=ref["q"],
                c10=ref["c10"],
            )
            for m in ("fixed", "adaptive")
        ], pd.DataFrame()
    feat.OUT = study.OUT = dest
    study.save("labels", f"{i:02}", f.assign(full=by + 1))
    old.data = lambda code: (f, raw, ids)
    feat.run(i, prepared=(ref, labels, ss, []))
    return pd.read_csv(dest / f"B_choices/{i:02}.csv", dtype={"s": str}).to_dict(
        "records"
    ), pd.read_csv(dest / f"B_candidates/{i:02}.csv", dtype={"s": str})


def trial_auto(sc, j, outer=-1):
    ident = sc * 100 + j
    dest = ROOT / f"auto/{outer}/{ident:04}"
    if (dest / "choices.csv").exists():
        return sc, j, outer
    start = time.perf_counter()
    raw, p, z, known = generate(sc, j, 1)
    n, d = raw.shape
    ids = [f"x{k + 1}" for k in range(d)]
    f = pd.DataFrame({"source_line": range(2, n + 2), "uik": range(1, n + 1)})
    c, order = old.canonical(raw, ids)
    atom = old.atom(d)
    if outer >= 0:
        x = old.draw(
            c,
            12000000 + ident * 100 + outer,
            "hyper" if outer < 2 or 10 <= outer < 22 else "multi",
        )
        raw = x[:, np.argsort(order)]
        c, order = old.canonical(raw, ids)
    base, labels = evaluate(c)
    ref = setting(base)[0]
    by = labels[key(ref)]
    k = len(np.unique(z)) if z is not None else 3

    def ari(y):
        return old.overlap(z, y)[0] if z is not None else np.nan

    ranks = pd.read_csv(ROOT / f"out/1/{sc:02}_{j:02}.csv", dtype={"s": str})
    fix = pd.read_csv(ROOT / "locked.csv", dtype={"s": str}).set_index("sc").loc[sc]
    a = fix.alg
    best = (
        ranks[(ranks.alg == a) & ~ranks.full]
        .sort_values(["ARI", "latent_loss", "s"], ascending=[False, True, True])
        .iloc[0]
    )
    checked, short, _ = old.search(c)
    bank = {s for s in (checked if d <= 6 else short) if 0 < old.coords(s, d) < d - 1}
    tic = time.perf_counter()
    ss, meta = feat.candidates(c, ref)
    bt = time.perf_counter() - tic
    single = min(
        (r for r in meta if r["arm"] == 1),
        key=lambda r: (r["viol"], r["dim"], r["loss"], r["s"]),
    )["s"]
    diag = lambda s: old.backmap(old.spec(s), order)
    arms = {"full": [atom], "B0": ss, "B0_single": [single]}
    costs = {"B0": bt, "B0_single": bt}
    if outer < 0:
        # Separate the historical bank from the larger diagnostic LG1 bank.
        bank_lg = (
            bank | set(extra(c)) | {tuple(x for x in atom if x != b) for b in atom}
        )
        tic = time.perf_counter()
        lg, simple, _, _ = screen(c, bank_lg, order)
        local = local_check(c, lg)
        costs["LG1"] = time.perf_counter() - tic
        tic = time.perf_counter()
        risk = risks(c, bank)
        rs = min(bank, key=lambda s: (risk[s][0], s))
        costs["risk"] = time.perf_counter() - tic
        tic = time.perf_counter()
        pipe = old.Pipeline(raw, ids)
        am = pipe.external(pipe.run(assignments_only=True)["A"][0])
        costs["A"] = time.perf_counter() - tic
        arms.update(
            {
                "LG1": [local],
                "risk": [rs],
                "A": [old.backmap(am, order)],
                **{nm: [simple[nm]] for nm in ["mean", "variance", "laplacian"]},
                "oracle_file": [diag(best.s)],
                "oracle_locked": [diag(fix.s)],
                "generator": [old.backmap(known, order)],
            }
        )
    else:
        lg = atom
        if outer >= 10:
            prior = (
                pd.read_csv(ROOT / f"auto/-1/{ident:04}/choices.csv", dtype={"s": str})
                .query("arm=='B0' and mode=='adaptive'")
                .iloc[0]
            )
            arms["fixed_positive"] = [diag(prior.s)]
    choices = []
    cands = []
    cache = {}
    gridcache = {atom: (base, labels)}
    with TemporaryDirectory() as folder:
        for arm, ss0 in arms.items():
            tic = time.perf_counter()
            if tuple(ss0) not in cache:
                cache[tuple(ss0)] = evaluate_set(
                    ident, f, raw, ids, c, order, ref, labels, ss0, Path(folder) / arm
                )
            outcome, tab = cache[tuple(ss0)]
            tes = time.perf_counter() - tic
            for row in outcome:
                s = diag(row["s"])
                y = old.fit(old.exact_matrix(c, s), (row["alg"], int(row["k"])))[0]
                choices.append(
                    dict(
                        sc=sc,
                        rep=j,
                        outer=outer,
                        arm=arm,
                        **row,
                        truth=ari(y),
                        base_truth=ari(by),
                        nom="|".join(ext(x, order) for x in ss0),
                        graph_panel=ext(lg, order),
                        n_nom=sum(x != atom for x in ss0),
                        nom_seconds=costs.get(arm, np.nan),
                        confirm_seconds=tes,
                    )
                )
            for r in tab.to_dict("records"):
                s = diag(r["s"])
                y = old.fit(old.exact_matrix(c, s), (r["alg"], int(r["k"])))[0]
                cands.append(
                    dict(
                        sc=sc, rep=j, arm=arm, true_ARI=ari(y), base_truth=ari(by), **r
                    )
                )
    if outer < 0:
        rows = []
        for role, s in [
            ("full", atom),
            ("file", diag(best.s)),
            ("locked", diag(fix.s)),
            ("generator", old.backmap(known, order)),
        ]:
            if s not in gridcache:
                gridcache[s] = evaluate(c, s)
            grid, labs = gridcache[s]
            for change, subset in [
                (
                    "known_k_fixed_alg",
                    [r for r in grid if r["k"] == k and r["alg"] == a],
                ),
                ("known_k_auto_alg", [r for r in grid if r["k"] == k]),
                ("auto_k_fixed_alg", [r for r in grid if r["alg"] == a]),
                ("auto_both", grid),
            ]:
                if subset:
                    r = setting(subset)[0]
                    ar = ari(labs[key(r)])
                    alg = r["alg"]
                    nr = r["k"]
                else:
                    alg = a
                    nr = k
                    ar = ari(old.fit(old.exact_matrix(c, s), (a, k))[0])
                rows.append(
                    dict(
                        sc=sc,
                        rep=j,
                        role=role,
                        s=ext(s, order),
                        change=change,
                        alg=alg,
                        k=nr,
                        ARI=ar,
                        bank=s in bank,
                        nominated=s in ss,
                    )
                )
        write(dest / "factor.csv", rows)
    if cands:
        write(dest / "candidates.csv", cands)
    for row in choices:
        row["seconds"] = time.perf_counter() - start
    write(dest / "choices.csv", choices)
    return sc, j, outer


if __name__ == "__main__":
    runjobs(
        trial_auto,
        [(s, j, -1) for s in range(len(SC)) for j in range(4)]
        + [(s, 0, o) for s in range(len(SC)) for o in range(4)],
    )
