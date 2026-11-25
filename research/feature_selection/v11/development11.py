from experiments11 import *


def run(sc, i):
    c, y, b = development(sc, i)
    tic = perf_counter()
    tr = Pipeline(c, [str(j) for j in range(c.shape[1])])
    w = tr.run()
    save(
        "development_new",
        dataset_key(sc, i),
        rows_for(tr, w, c, y, b, perf_counter() - tic),
    )
    grid = [
        dict(
            alg=r["alg"],
            k=r["k"],
            selected=rowkey(r) == w["base"],
            q=r["q"],
            sil=r["sil"],
            c10=r["c10"],
            H=r["H"],
            M=r["M"],
            smallJ_H=r["smallJ_H"],
            smallJ_M=r["smallJ_M"],
            bigJ_H=r["largeJ_H"],
            bigJ_M=r["largeJ_M"],
            true_ari=overlap(y, r["y"])[0] if y is not None else np.nan,
        )
        for r in tr.grid(tr.bits)
    ]
    save("development_grid", dataset_key(sc, i), grid)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        run(*map(int, arg.split("_")))
