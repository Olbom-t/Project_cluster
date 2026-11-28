"""Independent paired precision experiment. A draw is shared by both representations."""

from common_fs import *
from concurrent.futures import ProcessPoolExecutor, as_completed

MODELS = ("hyper", "multi")


def nominee(candidates):
    rows = candidates[(candidates["mode"] == "adaptive") & candidates.cluster].copy()
    if rows.empty:
        return None
    rows["uncertain"] = rows.status.eq("uncertain")
    return rows.sort_values(
        ["absolute", "uncertain", "q_upper", "dim", "s"],
        ascending=[False, False, True, True, True],
    ).iloc[0]


def measure(c, order, base, row, multiplicity, offset):
    bits = old.atom(c.shape[1])
    s = old.backmap(old.spec(row.s), order)
    bk = (base["alg"], int(base["k"]))
    ck = (row.alg, int(row.k))
    by = old.fit(old.exact_matrix(c, bits), bk)[0]
    cy = old.fit(old.exact_matrix(c, s), ck)[0]
    assert abs(old.overlap(by, cy)[0] - row.ari_base) < 1e-8

    def batch(start, count, stream):
        diffs = np.zeros((2, count, 2))
        scores = np.zeros_like(diffs)
        for h, model in enumerate(MODELS):
            for j in range(count):
                seed = stream + offset + 1000 * h + start + j
                x = old.draw(c, seed, model)
                b = old.overlap(by, old.fit(old.exact_matrix(x, bits), bk)[0])
                a = old.overlap(cy, old.fit(old.exact_matrix(x, s), ck)[0])
                scores[h, j] = [a[0], np.nan_to_num(a[1]).mean()]
                diffs[h, j] = scores[h, j] - [b[0], np.nan_to_num(b[1]).mean()]
        return diffs, scores

    t0 = time.perf_counter()
    pilot, _ = batch(0, 16, 42000000)
    sd = pilot.std(axis=1, ddof=1).max()
    alpha = 0.025 / (3 * multiplicity)
    n = next(
        (
            r
            for r in range(96, 385, 32)
            if old.quantile(r - 1, alpha) * sd / np.sqrt(r) <= 0.01
        ),
        384,
    )
    diff, scores = batch(0, n, 52000000)

    def summarize(r):
        v = diff[:, :r]
        avg = v.mean(1)
        absolute = scores[:, :r].mean(1)
        status, lo, hi, gain = old.status(v, multiplicity, r)
        quality_gain = bool(row.q_upper < -old.v.eps(base["q"]))
        relative = bool(
            row.cluster
            and status == "NI"
            and absolute[0, 0] >= 0.5
            and absolute[1, 0] > 0
        )
        return dict(
            status=status,
            accept=bool(
                row.absolute and relative and (row.geo or gain or quality_gain)
            ),
            relative=relative,
            improved=bool(relative and (gain or quality_gain)),
            both=bool(relative and gain and quality_gain),
            gain=bool(gain),
            quality_gain=quality_gain,
            reps=r,
            H=absolute[0, 0],
            M=absolute[1, 0],
            halfwidth=(avg - lo).max(),
            **{
                k + tag: val[h, j]
                for k, val in [("delta", avg), ("lo", lo), ("hi", hi)]
                for h, hm in enumerate("HM")
                for j, metric in enumerate(("ARI", "J"))
                for tag in [hm + metric]
            },
        )

    for r in (12, 32, 96):
        short = summarize(r)
        if short["status"] != "uncertain" or not row.absolute:
            break
    long = summarize(n)
    out = [
        dict(
            stage="pilot" if j < 16 else "confirm",
            rep=j + 1 if j < 16 else j - 15,
            model=model,
            delta_ARI=delta[0],
            delta_J=delta[1],
        )
        for h, model in enumerate(MODELS)
        for j, delta in enumerate(np.vstack((pilot[h], diff[h])))
    ]
    return dict(
        s=row.s,
        alg=row.alg,
        k=row.k,
        absolute=bool(row.absolute),
        geo=bool(row.geo),
        prior=row.status,
        old_accept=bool(row.accept),
        multiplicity=multiplicity,
        pilot_sd=sd,
        target_met=long["halfwidth"] <= 0.01,
        seconds=time.perf_counter() - t0,
        **{"short_" + k: v for k, v in short.items()},
        **{"long_" + k: v for k, v in long.items()},
    ), out


def run_one(i):
    f, c, names, _, _ = load(i)
    c, order = old.canonical(c, names)
    candidates = read("B_candidates", i, "B0")
    row = nominee(candidates)
    info = dict(file=i, applicable=row is not None)
    if row is not None:
        ref = read("summary", i, "B0").iloc[0]
        m = len(candidates.drop_duplicates(["s", "alg", "k"]))
        new, pairs = measure(
            c,
            order,
            {"alg": ref.base_alg, "k": ref.base_k, "q": ref.base_Q},
            row,
            m,
            i * 2500,
        )
        info.update(new)
        write(OUTPUT / "P" / "pairs" / f"{i:02}.csv", pairs)
    write(OUTPUT / "P" / "summary" / f"{i:02}.csv", [info])
    return i


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        for task in as_completed(
            [
                pool.submit(run_one, i)
                for i in IDS
                if not (OUTPUT / "P" / "summary" / f"{i:02}.csv").exists()
            ]
        ):
            print("P", task.result(), flush=True)
