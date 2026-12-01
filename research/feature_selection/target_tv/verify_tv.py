from run_tv import HERE, DEV, real_dir, src, old, pd, np, read, group, crit, GRID
from engine_tv import Tree
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile
from openpyxl import load_workbook
from pathlib import Path


def check_baseline(i):
    path = HERE / "out" / f"{i:02}"
    f, raw, ids, _, _ = src(i)
    c, order = old.canonical(raw, ids)
    native = read(path / "native.csv").iloc[0]
    orig = read(path / "labels.csv")
    assert list(orig.source_line) == list(f.source_line) and list(orig.uik) == list(
        f.uik
    )
    assert len(orig) == len(f) and orig.source_line.is_unique
    baseline = read(real_dir(i) / f"labels/{i:02}.csv").full.to_numpy() - 1
    assert np.array_equal(baseline, orig.baseline - 1)
    D = old.exact_matrix(c, old.atom(len(ids)))
    y = orig.candidate.to_numpy() - 1
    independent = old.geometry(old.order_matrix(D), y, int(native.k), True)
    for field in ["q", "median", "q90", "c5", "c10", "c15", "c20", "worst", "bigq"]:
        assert np.isclose(independent[field], native[field], atol=2e-12, rtol=0), (
            i,
            field,
        )
    assert np.bincount(y).min() >= 12 and int(native.k) == len(np.unique(y))
    for m in ("hyper", "multi"):
        for j in range(16):
            arc = (
                read(real_dir(i) / f"outer/{i:02}_{m}_{j:02}.csv")
                .query("mode=='joint'")
                .iloc[0]
            )
            x = old.draw(c, 8121000 + i * 1000 + j + 100000 * (m == "multi"), m)
            x, _ = old.canonical(x, [ids[a] for a in order])
            by = old.fit(
                old.exact_matrix(x, old.atom(len(ids))), (arc.alg, int(arc.k))
            )[0]
            assert np.isclose(old.overlap(baseline, by)[0], arc.ari, rtol=0, atol=1e-12)
    return len(f)


if __name__ == "__main__":
    with ProcessPoolExecutor(2) as pool:
        assert sum(pool.map(check_baseline, DEV)) == 20953
    print(
        "Исходные квантили и C5/C10/C15/C20 всех 10 кандидатов независимо совпали с ядром 12.0-D. Подтверждены все 320 архивных сравнений ARI и 20 953 ключа УИК."
    )
