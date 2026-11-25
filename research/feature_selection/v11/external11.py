"""Rerun screen, resolution, whole-file gates and assignments after each shared draw."""

from experiments11 import *


def one(key, model, i, *, assignments_only=True, section="external"):
    syn = key.startswith("S")
    if not syn and not eligible():
        raise RuntimeError("Synthetic validation required")
    if syn:
        sc, j = map(int, key[1:].split("_"))
        c, y, blocks = generate(sc, j)
        ids = [str(l) for l in range(c.shape[1])]
        obs = pd.read_csv(OUT / "new" / (dataset_key(sc, j) + ".csv"), dtype={"s": str})
    else:
        _, c, ids = data(key)
        y = None
        blocks = []
        obs = pd.read_csv(OUT / "historical" / (key + ".csv"), dtype={"s": str})
    force = obs.set_index("kind")
    ca, order = canonical(c, ids)
    inverse = np.argsort(order)
    seed = (
        93001000
        + (1000000 if model == "multi" else 0)
        + i
        + 1000 * (sc * 23 + j if syn else int(key))
    )
    x = draw(ca, seed, model)[:, inverse]
    tic = perf_counter()
    tr = Pipeline(x, ids)
    w = tr.run(assignments_only=True) if assignments_only else tr.run()
    rows = []
    for mode, k in w.items():
        ref = force.loc[mode]
        orig = (spec(ref.s), ref.alg, int(ref.k))
        other = tr.external(k[0])
        z = fit(exact_matrix(c, orig[0]), orig[1:])[0]
        xx = tr.full(k)["y"]
        fixed = fit(exact_matrix(x, orig[0]), orig[1:])[0]
        rows.append(
            dict(
                kind=mode,
                rep=i,
                model=model,
                s=name(other),
                alg=k[1],
                k=k[2],
                original=ref.s,
                original_k=orig[2],
                same_set=other == orig[0],
                same_k=k[2] == orig[2],
                same_config=(other, k[1], k[2]) == orig,
                reduced=coords(other, c.shape[1]) < c.shape[1] - 1,
                ari_procedure=overlap(z, xx)[0],
                ari_fixed=overlap(z, fixed)[0],
                q=tr.full(k)["q"],
                c10=tr.full(k)["c10"],
                seconds=perf_counter() - tic,
                **evaluation(other, y, xx, c.shape[1], blocks),
            )
        )
    save(section, f"{key}-{model}-{i:02}", rows)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--literal-check",
        action="store_true",
        help="Run every finalist and store a separate comparison record",
    )
    parser.add_argument("cases", nargs="+", metavar="FILE-MODEL-REP")
    args = parser.parse_args()
    for arg in args.cases:
        key, m, i = arg.split("-")
        if args.literal_check:
            one(key, m, int(i), assignments_only=False, section="timing_check")
        else:
            one(key, m, int(i))
