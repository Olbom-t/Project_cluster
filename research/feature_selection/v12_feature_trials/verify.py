"""Independently link outputs, masks, refits and row identities before delivery."""

from common_fs import *
from hashlib import sha256
from openpyxl import load_workbook
from scipy.stats import t
from zipfile import ZipFile
import subprocess


def checksum(path):
    return sha256(path.read_bytes()).hexdigest()


def check_manifest(manifest):
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert checksum(manifest.parent / name) == expected, name


def main():
    from tables import ARMS, SCENARIOS

    check_manifest(ROOT / "INITIAL.sha256")
    check_manifest(BASE / "EV1_receipt2" / "SHA256SUMS")
    check_manifest(BASE / "v12" / "SHA256SUMS")
    assert checksum(ROOT / "BASELINE_20.csv") == checksum(
        BASE / "EV1_receipt2/tables/summary_20.csv"
    )
    tables = ROOT / "tables"
    real = pd.read_csv(tables / "Варианты 20.csv", dtype={"s": str})
    syn = pd.read_csv(tables / "Синтетика 48.csv", dtype={"s": str})
    ytab = pd.read_csv(tables / "Метки 38733.csv")
    assert len(ytab) == 38733 and not ytab.duplicated(["file", "source_line"]).any()
    assert len(real) == 20 * 6 and len(syn) == 48 * 6
    fits = 0
    pp = 0
    for i in IDS:
        f, c, names, truth, z = load(i)
        a, order = old.canonical(c, names)
        d = c.shape[1]
        chosen = (real if i < 100 else syn).query("file==@i")
        labs = ytab[ytab.file == i] if i < 100 else None
        if i < 100:
            assert np.array_equal(f.source_line, labs.source_line) and np.array_equal(
                f.uik.astype(str), labs.uik.astype(str)
            )
        for row in chosen.itertuples():
            masks = old.spec(row.s)
            dim = old.coords(masks, d)
            assert dim == row.dim and row.reduced == (dim < d - 1)
            assert (
                len(set(row.s.split("."))) == len(masks)
                and sum(x.bit_count() for x in masks) == sum(masks).bit_count()
            )
            if row.arm == "P" and i >= 100:
                continue
            y = (
                labs[row.arm].to_numpy()
                if i < 100
                else pd.read_csv(
                    OUTPUT / row.arm / "B_labels" / f"{i:02}_adaptive.csv"
                ).label.to_numpy()
            )
            assert (
                y.min() == 1
                and y.max() == row.k
                and len(np.unique(y)) == row.k
                and len(y) == len(f)
            )
            if row.arm == "B0" or row.reduced:
                yy = (
                    old.fit(
                        old.exact_matrix(a, old.backmap(masks, order)), (row.alg, row.k)
                    )[0]
                    + 1
                )
                assert np.array_equal(yy, y), (i, row.arm)
                fits += 1
            if row.reduced:
                assert row.C >= 0.9
        b = read("summary", i, "B0").iloc[0]
        r = read("summary", i, "R").iloc[0]
        l = read("summary", i, "L").iloc[0]
        assert b.nom == r.nom and r.bank == b.bank and l.bank == b.bank + l.added
        p = read("summary", i, "P").iloc[0]
        if p.applicable:
            v = read("pairs", i, "P")
            pc = v[v.stage == "confirm"]
            length = int(p.long_reps)
            assert (
                set(pc.model) == {"hyper", "multi"}
                and pc.groupby("model").size().eq(length).all()
            )
            delta = np.stack(
                [
                    pc[pc.model == m]
                    .sort_values("rep")[["delta_ARI", "delta_J"]]
                    .to_numpy()
                    for m in ("hyper", "multi")
                ]
            )
            verdict, lo, hi, gain = old.status(delta, int(p.multiplicity), length)
            assert verdict == p.long_status and bool(gain) == p.long_gain
            assert np.allclose(
                lo.ravel(),
                [p.long_loHARI, p.long_loHJ, p.long_loMARI, p.long_loMJ],
                atol=1e-12,
            )
            assert np.allclose(
                hi.ravel(),
                [p.long_hiHARI, p.long_hiHJ, p.long_hiMARI, p.long_hiMJ],
                atol=1e-12,
            )
            pp += 1
    fixed = pd.read_csv(tables / "Взаимодействия.csv", dtype={"s": str})
    sensitivity = pd.read_csv(tables / "Устойчивость операций.csv", dtype={"s": str})
    matches = fixed.merge(
        sensitivity,
        on=["file", "s", "operation"],
        how="outer",
        indicator=True,
        validate="one_to_one",
    )
    assert matches._merge.eq("both").all() and sensitivity.pairs.eq(12).all()
    assert (
        sensitivity.file.nunique() == 68
        and np.isfinite(
            sensitivity[["delta_hyper", "delta_multi", "se_hyper", "se_multi"]]
        )
        .all()
        .all()
    )
    with ZipFile(ROOT / "FS12-D.xlsx") as z:
        assert z.testzip() is None
    wb = load_workbook(ROOT / "FS12-D.xlsx", read_only=True)
    assert wb["Метки 38733"].max_row == 38734 and wb["Сводка 20"].max_row == 21
    for fn in tables.glob("*.csv"):
        assert (
            fn.stem in wb.sheetnames and wb[fn.stem].max_row == len(pd.read_csv(fn)) + 1
        ), fn.name
    wb.close()
    replay = pd.read_csv(tables / "Повторы.csv")
    assert replay.groupby(["file", "arm", "model"]).size().eq(8).all()
    summary = f"FS12-D: 20 real files, 38733 rows, 48 fresh synthetic files. {fits} exact label refits. {pp} paired interval recalculations. XLSX row counts and CRC verified. Initial, v12 and EV1 manifests verified.\n"
    (ROOT / "VERIFY.txt").write_text(summary)
    print(summary, end="")


if __name__ == "__main__":
    main()
