from summarize import *
from hashlib import sha256
from openpyxl import load_workbook
from zipfile import ZipFile


def verify():
    for path in ("DESIGN.sha256", "LOCK.sha256"):
        exp, nm = (ROOT / path).read_text().strip().split("  ")
        assert sha256((ROOT / nm).read_bytes()).hexdigest() == exp
    assert len(all_masks(4)) == 45 and len(all_masks(5)) == 195
    seen = set()
    locks = csv(ROOT / "locked.csv").set_index("sc")
    samples = 0
    for phase, count in [(0, 4), (1, 20)]:
        files = sorted((ROOT / f"out/{phase}").glob("*.csv"))
        assert len(files) == len(SC) * count
        for f in files:
            sc, j = map(int, f.stem.split("_"))
            c, p, z, _ = generate(sc, j, phase)
            h = sha256(c.tobytes()).hexdigest()
            assert h not in seen
            seen.add(h)
            g = csv(f)
            d = c.shape[1]
            assert not g.duplicated(["alg", "s"]).any() and g.full.sum() == 3
            assert set(g.alg) == {"hierarchy", "medoids", "ward"}
            if d <= 5:
                assert set(g[~g.full].s) == {old.name(s) for s in all_masks(d)}
            if z is not None and phase == 1:
                row = locks.loc[sc]
                subset = g[(g.s == row.s) & (g.alg == row.alg)].iloc[0]
                yy = old.fit(
                    old.exact_matrix(c, old.spec(row.s)), (row.alg, int(subset.k))
                )[0]
                assert abs(old.overlap(z, yy)[0] - subset.ARI) < 1e-10
                samples += 1
    for i in range(1, 21):
        g = csv(ROOT / f"real/{i:02}/grid.csv")
        s = csv(ROOT / f"real/{i:02}/labels.csv")
        h = csv(LG / f"results/native/labels/{i}.csv")
        assert (
            np.array_equal(s.source_line, h.source_line)
            and np.array_equal(s.label, h.full)
            and s.uik.astype(str).equals(h.uik.astype(str))
        )
        if g.d.iloc[0] == 4:
            assert (~g.full).sum() == 45
        for f in ("paired", "stability_check"):
            q = csv(ROOT / f"real/{i:02}/{f}.csv")
            assert len(q) == 128 and not q.duplicated(["role", "model", "rep"]).any()
    tables = ROOT / "tables"
    r = csv(tables / "Метки 38733.csv")
    assert len(r) == 38733 and not r.duplicated(["file", "source_line"]).any()
    assert (
        len(csv(tables / "Условия.csv")) == 17
        and len(csv(tables / "Синтетика по файлам.csv")) == 340
    )
    assert (
        len(csv(tables / "Причина потери.csv")) == 64
        and len(csv(tables / "Состав и структура.csv")) == 1088
    )
    assert len(csv(tables / "Дополнительные повторы.csv")) == 144
    w = load_workbook(ROOT / "Oracle_limits.xlsx", read_only=True)
    for f in tables.glob("*.csv"):
        assert w[f.stem].max_row == len(pd.read_csv(f)) + 1, f
    w.close()
    with ZipFile(ROOT / "Oracle_limits.xlsx") as z:
        assert z.testzip() is None
    print(
        f"{len(seen)} unique inputs, {samples} locked ARI refits, 20 real full label vectors, 40 paired confirmation series, workbook dimensions and CRC verified."
    )


if __name__ == "__main__":
    verify()
