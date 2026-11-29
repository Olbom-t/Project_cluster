from graph import *
import hashlib, zipfile, sys
from openpyxl import load_workbook


def verify():
    total = 0
    R = HERE / "results"
    read = lambda f: pd.read_csv(f, dtype={"s": str, "nominee": str, "structural": str})
    manifest = (HERE / "DESIGN.sha256").read_text().split()[0]
    assert manifest == hashlib.sha256((HERE / "PROTOCOL.md").read_bytes()).hexdigest()
    for i in FILES:
        f, c, names, p, z = dataset(i)
        if i < 200:
            total += len(c)
        for tag in ("native", "outer0", "outer1", "outer2", "outer3"):
            data = read(R / tag / "summary" / f"{i}.csv")
            r = data.query("arm=='local' and mode=='adaptive'").iloc[0]
            labs = read(R / tag / "labels" / f"{i}.csv")
            assert len(f) == len(labs) and np.array_equal(
                f.source_line, labs.source_line
            )
            assert (
                np.array_equal(labs.uik.astype(str), f.uik.astype(str))
                and labs.label.nunique() == r.k
                and labs.label.min() == 1
            )
            if r.reduced:
                assert r.c10 >= 0.9 and r.structural == r.s
        if i in [1, 200, 235]:
            a = c[:550]
            bits = old.atom(c.shape[1])
            h = max(scales(len(a)))
            matrix, order = ordered(a, bits)
            assert np.array_equal(fast(a, bits, h), order[:, :h])
            pack_a = matrix, order, ranks(order)
            for sc in scales(len(a)):
                m = metrics(pack_a, pack_a, sc)
                assert (
                    m["trust"] == m["continuity"] == m["J"] == 1
                    and m["q99"] == m["local_tv"] == 0
                )
            if i == 200:
                assert np.array_equal(matrix, ordered(c, (1, 2, 4, 24))[0])
    assert total == 38733
    # Verify common draws and simultaneous gain classification.
    s = pd.read_csv(HERE / "tables/Парная устойчивость.csv")
    for i, g in s.groupby("file"):
        r = read(R / "native/summary" / f"{i}.csv").iloc[0]
        if r.nominee != old.name(old.atom(int(r.d))):
            assert bool(g.lower.min() > -0.02) == bool(r.NI)
    w = load_workbook(HERE / "Local_graph.xlsx", read_only=True)
    assert w["Сводка"].max_row == 57 and w["Полные повторы"].max_row == 225
    assert w["Метки УИК"].max_row == 1 + sum(len(dataset(i)[0]) for i in FILES)
    w.close()
    with zipfile.ZipFile(HERE / "Local_graph.xlsx") as z:
        assert z.testzip() is None
    print(
        "56 native runs, 224 full replays, 38733 real assignments, analytic isometry and exact nearest-neighbor checks, XLSX OK."
    )


if __name__ == "__main__":
    verify()
