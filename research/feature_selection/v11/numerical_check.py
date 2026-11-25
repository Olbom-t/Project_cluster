from experiments11 import *


def run(sc, j):
    c, y, b = generate(sc, 12 + j)
    tic = perf_counter()
    a = Pipeline(c, [str(i) for i in range(c.shape[1])])
    w = a.run()
    rows = rows_for(a, w, c, y, b, perf_counter() - tic) + original_rows(c, y, b)
    for r in rows:
        r.update(sc=sc, rep=12 + j, tier=j)
    save("numerical_holdout", dataset_key(sc, 12 + j), rows)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        run(*map(int, arg.split("_")))
