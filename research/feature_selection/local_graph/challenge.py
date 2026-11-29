"""One-finalist diagnostic controls at equal confirmation budget."""

from graph import *
from concurrent.futures import ProcessPoolExecutor, as_completed

N = HERE / "results/native"


def compute(i):
    out = HERE / "results/control" / f"{i}.csv"
    if out.exists():
        return i
    f, raw, names, _, _ = dataset(i)
    c, order = old.canonical(raw, names)
    d = len(names)
    sc = pd.read_csv(N / "screen" / f"{i}.csv", dtype={"s": str})
    sc["ok"] = sc.apply(passes, axis=1)
    sc = (
        sc[sc.dim < d - 1]
        .groupby("s", as_index=False)
        .agg(n=("ok", "sum"), dim=("dim", "first"), q99=("q99", "max"), J=("J", "min"))
    )
    sc["canon"] = sc.s.map(lambda x: old.backmap(old.spec(x), order))
    closest = (
        sc.sort_values(
            ["n", "dim", "q99", "J", "canon"],
            ascending=[False, True, True, False, True],
        )
        .iloc[0]
        .s
    )
    if i < 200:
        hist = real_dir(i) / f"B_screen/{i:02}.csv"
    else:
        hist = N / "cluster/B0/B_screen" / f"{i}.csv"
    if hist.exists():
        meta = pd.read_csv(hist, dtype={"s": str}).to_dict("records")
    else:
        rr, ll = evaluate(c)
        _, meta0 = feat.candidates(c, setting(rr)[0])
        meta = [dict(r, s=old.name(old.remap(r["s"], order))) for r in meta0]
    matched = min(
        (r for r in meta if r["arm"] == 1),
        key=lambda r: (
            r["viol"],
            r["dim"],
            r["loss"],
            old.backmap(old.spec(r["s"]), order),
        ),
    )["s"]
    b = (
        pd.read_csv(N / "summary" / f"{i}.csv", dtype={"s": str})
        .query("arm=='full' and mode=='adaptive'")
        .iloc[0]
    )
    by = pd.read_csv(N / "labels" / f"{i}.csv").full.to_numpy() - 1
    ref = None
    outcomes = []
    cache = {}
    for arm, s in [("closest", closest), ("B0_single", matched)]:
        if s not in cache:
            for path in (N / "cluster").glob(f"*/B_candidates/{i:02}.csv"):
                df = pd.read_csv(path, dtype={"s": str})
                if set(df.s) == {s}:
                    break
            else:
                if ref is None:
                    M = old.exact_matrix(c, old.atom(d))
                    ref = old.geometry(old.order_matrix(M), by, int(b.k), True)
                    ref.update(
                        alg=b.alg, k=int(b.k), sil=old.silhouette(M, by, int(b.k))
                    )
                    del M
                old.data = lambda code: (f, raw, names)
                feat.OUT = study.OUT = HERE / "results/diagnostic_cluster" / arm
                study.save("labels", f"{i:02}", f.assign(full=by + 1))
                feat.run(
                    i,
                    prepared=(
                        ref,
                        {key(ref): by},
                        [old.backmap(old.spec(s), order)],
                        [],
                    ),
                )
                df = pd.read_csv(
                    feat.OUT / f"B_candidates/{i:02}.csv", dtype={"s": str}
                )
            cache[s] = df
        outcomes += cache[s].assign(file=i, arm=arm).to_dict("records")
    write(out, outcomes)
    return i


def one(i):
    import fcntl
    from tempfile import gettempdir
    import hashlib

    token = hashlib.sha256(str(HERE).encode()).hexdigest()[:14]
    with (Path(gettempdir()) / f"lg1-{token}-{i}.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        return compute(i)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        for job in as_completed([pool.submit(one, i) for i in FILES]):
            print(job.result(), flush=True)
