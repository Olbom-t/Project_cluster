from td1_runs import HERE, OUT, DEV, read, src, real_dir, np, old
from criterion import concordance
from scipy.stats import beta
from zipfile import ZipFile
from openpyxl import load_workbook


def check():
    split = read(HERE / "SPLIT.csv")
    assert (
        len(split) == 20
        and len(DEV) == 10
        and (split.query("development").groupby("d").size().values == [5, 5]).all()
    )
    assert DEV == (2, 3, 5, 6, 7, 10, 14, 16, 17, 19)
    r = read(HERE / "tables/Реальные кампании.csv")
    y = read(HERE / "tables/Основные метки.csv")
    repeats = read(HERE / "tables/Модельные повторы.csv")
    assert (
        set(r.file) == set(DEV)
        and set(y.file) == set(DEV)
        and set(repeats.file) == set(DEV)
    )
    assert (
        len(repeats) == 320
        and (repeats.groupby(["file", "model"]).rep.nunique() == 16).all()
    )
    assert (
        not r.reduced.any()
        and not repeats.reduced.any()
        and (r.folds == 0).all()
        and not repeats.reference.any()
    )
    assert r.worst.isna().all() and np.allclose(r.worst_group_q, r.base_worst_group_q)
    assert (repeats.same & repeats.same_nom).all() and np.allclose(
        repeats.ARI, repeats.base_ARI
    )
    assert (
        len(y) == 20953
        and not y.duplicated(["file", "source_line"]).any()
        and y.primary.notna().all()
    )
    assert (y.primary == y.full).all()
    for i in DEV:
        f, c, ids, _, _ = src(i)
        native = r[r.file == i].iloc[0]
        archive = read(real_dir(i) / f"labels/{i:02}.csv")
        tab = y[y.file == i]
        assert np.array_equal(f.source_line, tab.source_line) and list(f.uik) == list(
            tab.uik
        )
        assert np.array_equal(tab.primary, archive.full) and sorted(
            tab.primary.unique()
        ) == list(range(1, int(native.k) + 1))
        assert (
            native.dim == len(ids) - 1 and native.maxloss == native.reconstruction == 0
        )
        assert set(native.s.split(".")) == set(map(str, old.atom(len(ids))))
    syn = read(HERE / "tables/Синтетика по файлам.csv")
    main = syn.query("role=='TD1'")
    assert len(main) == 384 and (main.groupby(["sc", "n"]).rep.nunique() == 32).all()
    assert len(syn.query("role=='12D_B'")) == 40 and len(syn.query("role=='LG1'")) == 40
    assert not main.query("sc in (3,5)").reduced.any()
    assert (
        main.reduced.sum() == 36
        and (main.status == "geometry").sum() == 30
        and (main.status == "type_gain").sum() == 6
    )
    locked = read(OUT / "audit/latent.csv").query("role=='OL1_locked'")
    assert len(locked) == 128 and locked.in_bank.all()
    original = read(HERE.parent / "oracle_limits/tables/Причина потери.csv")
    prop = read(HERE.parent / "oracle_limits/tables/Свойства генераций.csv")
    q = original[original.any_useful].merge(prop, on=["sc", "rep"])
    assert len(q) == 47 and (q.truth_C10 < 0.9).sum() == 45
    # Nonuniform classes and tied distances. Check each exact rank against explicit pairs.
    z = np.array([1, 1, 1, 1, 1, 2, 2])
    D = np.abs(np.arange(7)[:, None] // 2 - np.arange(7)[None, :] // 2).astype(float)
    u = []
    for i in range(len(z)):
        left = D[i, (z == z[i]) & (np.arange(len(z)) != i)]
        right = D[i, z != z[i]]
        u.append((left[:, None] < right).mean() + 0.5 * (left[:, None] == right).mean())
    levels = np.unique(z)
    got = concordance(D, z, levels)
    assert np.allclose(got, [np.mean(np.array(u)[z == k]) for k in levels])
    assert np.isclose(got @ (np.bincount(z)[levels] / len(z)), np.mean(u))
    assert not np.isclose(got.mean(), np.mean(u))
    assert all(0.0 <= v <= 1 for v in got)
    assert not (r[["c5", "c10", "c15", "c20"]].diff(axis=1).iloc[:, 1:] < 0).any().any()
    assert np.isclose(beta.ppf(0.95, 1, 32), 0.089368, atol=1e-5)
    with ZipFile(HERE / "TD1.xlsx") as book:
        assert book.testzip() is None
    wb = load_workbook(HERE / "TD1.xlsx", read_only=True)
    assert len(wb.sheetnames) == 20 and wb["Основные метки"].max_row == 20954
    assert wb["Модельные повторы"].max_row == 321
    for sheet in wb.sheetnames:
        assert wb[sheet].max_row == len(read(HERE / "tables" / (sheet + ".csv"))) + 1
    wb.close()
    with ZipFile(HERE / "MACRO_ARCHIVE.zip") as arch:
        assert (
            arch.testzip() is None
            and len([q for q in arch.namelist() if q.startswith("results/synthetic/")])
            == 384
        )
    print(
        "TD1 verified: 10 campaigns, 20953 assignments, 320 procedure repeats, 384 fresh synthetic files, 40 matched historical controls per method, 20 workbook sheets."
    )


if __name__ == "__main__":
    check()
