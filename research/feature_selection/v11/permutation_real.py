from experiments11 import *


def audit(key):
    f, c, ids = data(key)
    order = np.random.default_rng(210811).permutation(len(ids))
    a = Pipeline(c[:, order], [ids[j] for j in order])
    w = a.run()
    rows = []
    old = pd.read_csv(OUT / "historical" / (key + ".csv"), dtype={"s": str}).set_index(
        "kind"
    )
    labels = pd.read_csv(OUT / "labels" / (key + ".csv"))
    for mode, k in w.items():
        rr = old.loc[mode]
        same = (remap(a.external(k[0]), order), k[1], k[2]) == (
            spec(rr.s),
            rr.alg,
            rr.k,
        )
        lab = np.array_equal(a.full(k)["y"] + 1, labels[mode])
        assert same and lab
        rows.append(dict(kind=mode, same=same, labels=lab, n=len(c)))
    save("perm_real", key, rows)


if __name__ == "__main__":
    import time

    for k in sys.argv[1:]:
        while not (OUT / "labels" / (k + ".csv")).exists():
            time.sleep(4)
        audit(k)
