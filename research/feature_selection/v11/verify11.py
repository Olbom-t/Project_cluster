import hashlib
from openpyxl import load_workbook
from publish11 import *
from experiments11 import eligible, spec


def main():
    assert eligible()
    counts = {
        "new": 96,
        "replay": 84,
        "swaps": 84,
        "invariants": 36,
        "new_candidates": 96,
        "permuted": 24,
        "intensity70": 24,
        "numerical_holdout": 24,
        "historical": 12,
        "historical_candidates": 12,
        "historical_controls": 3,
        "compromises": 6,
        "perm_real": 2,
        "decomposition": 12,
        "group_stability": 12,
    }
    for name, n in counts.items():
        assert len(list((OUT / name).glob("*.csv"))) == n, (name, n)
    inv = collect("invariants")
    g = inv[
        (sc_from_file(inv) == 3) & (inv.fmt == "rational") & (inv["draw"] == "original")
    ]
    assert (
        len(g) == 192
        and g.same_matrix.all()
        and g.same_labels.all()
        and (g.nummax == 0).all()
    )
    assert inv.loc[inv.same_matrix, "same_labels"].all()
    assert collect("permuted").same.all() and collect("perm_real").labels.all()
    a = collect("new")
    known = a[(a.kind == "A") & a.sc.isin([1, 2])]
    assert len(known) == 24 and known.exact.all() and np.allclose(known.latent, 1)
    c = pd.concat([collect("new_candidates"), collect("historical_candidates")])
    yes = c[c.status == "NI"]
    assert (
        yes[["lo_ariH", "lo_ariM", "lo_peerH", "lo_peerM"]].min(axis=1) > -0.02 + 1e-12
    ).all()
    assert set(c.loc[c.status.isin(["NI", "harm", "uncertain"]), "reps"]) <= {
        12,
        32,
        96,
    }
    for checkfile in (OUT / "timing_check").glob("*.csv"):
        fast = pd.read_csv(checkfile).drop(columns="seconds")
        literal = pd.read_csv(OUT / "external" / checkfile.name).drop(columns="seconds")
        pd.testing.assert_frame_equal(fast, literal, check_exact=True)
    assert len(list((OUT / "timing_check").glob("*.csv"))) == 4
    r = collect("historical")
    g = collect("groups")
    labels = collect("labels")
    assert len(labels) == 29743 and not labels.duplicated(["file", "source_line"]).any()
    for z in r.itertuples():
        rows = labels[labels.file == z.file][z.kind]
        assert rows.nunique() == z.k and rows.min() == 1 and rows.max() == z.k
        groups = g[(g.file == z.file) & (g.kind == z.kind)]
        np.testing.assert_array_equal(np.bincount(rows)[1:], groups.n)
        for level in (5, 10, 15, 20):
            np.testing.assert_allclose(
                getattr(z, "c" + str(level)),
                groups.loc[groups.upper <= level / 100 + 1e-12, "n"].sum() / len(rows),
                atol=1e-11,
            )
        if z.kind == "B" and z.stability != "reference":
            assert z.stability == "NI" and z.class_suff
    e = collect("external")
    ex = e[~e.file.str.startswith("S")]
    sy = e[e.file.str.startswith("S")]
    expected_real = {
        f"{key:02}-{m}-{i:02}"
        for key in range(1, 13)
        for m in ("hyper", "multi")
        for i in range(32 if key == 11 else 2)
    }
    expected_synthetic = {
        f"S{sc}_0-{m}-{i:02}"
        for sc in range(1, 9)
        for m in ("hyper", "multi")
        for i in range(4)
    }
    assert set(ex.file) == expected_real and set(sy.file) == expected_synthetic
    assert not e.duplicated(["file", "kind"]).any()
    assert all(
        set(h.kind) == {"base", "A", "B", "fixed_B"} for _, h in e.groupby("file")
    )
    assert ((e.ari_procedure >= -1) & (e.ari_procedure <= 1)).all()
    assert all(
        g.rep.eq(int(key.rsplit("-", 1)[1])).all()
        and g.model.eq(key.rsplit("-", 2)[1]).all()
        for key, g in e.groupby("file")
    )
    rb = load_workbook(ROOT / "TABLES.xlsx", read_only=True)
    assert (
        rb["Назначения УИК"].max_row == 29744
        and rb["Новые 96"].max_row == 769
        and rb["Итоги 12"].max_row == 49
    )
    assert rb["Внешний выбор"].max_row == len(e) + 1
    assert rb["Устойчивость групп"].max_row == len(collect("group_stability")) + 1
    rb.close()
    print(
        f"Проверены 84 архивных, 96 независимых и 24 дополнительных генерации, точная инвариантность, 29 743 уникальные метки основной типологии, все четыре охвата, {ex.file.nunique()} исторических и 64 синтетических полных внешних повторов, граничное уточнение и книга Excel."
    )


if __name__ == "__main__":
    main()
