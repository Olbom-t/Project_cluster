from study import *
from replay12 import coverage_bound
from openpyxl import load_workbook
from hashlib import sha256


def invariants():
    group = np.repeat(np.arange(4), [60, 30, 20, 10])
    _, peer, g = chance(group, group, 8751)
    np.testing.assert_allclose(peer, 1)
    np.testing.assert_allclose(g, 1)
    rng = np.random.default_rng(551)
    adjusted = [
        chance(group, rng.permutation(group), 700 + i)[1].mean() for i in range(80)
    ]
    assert abs(np.mean(adjusted)) < 0.02
    c, y = sample(3, 4)
    ids = list(map(str, range(c.shape[1])))
    canon, ix = old.canonical(c, ids)
    permutation = np.random.default_rng(119).permutation(len(ids))
    other, _ = old.canonical(c[:, permutation], [ids[j] for j in permutation])
    assert np.array_equal(canon, other)
    g, l = evaluate(canon)
    r, msg = setting(g)
    gg, ll = evaluate(other)
    assert key(setting(gg)[0]) == key(r) and np.array_equal(l[key(r)], ll[key(r)])
    F = old.exact_matrix(canon, old.atom(c.shape[1]))
    for row in g:
        assert (
            row["c10"]
            <= row["obs10"] + 1e-12
            <= coverage_bound(F, l[key(row)], row["k"]) + 3e-12
        )
    for domain in [g, g[::-1]]:
        assert key(setting(domain)[0]) == key(r)
    for code, model, j in [("09", "hyper", 0), ("10", "multi", 1)]:
        _, c, ids = old.data(code)
        c, order = old.canonical(c, ids)
        x = old.draw(
            c, 8121000 + int(code) * 1000 + j + 100000 * (model == "multi"), model
        )
        x, _ = old.canonical(x, [ids[t] for t in order])
        ref = pd.read_csv(OUT / "decisions" / f"{code}.csv").iloc[0]
        ident = (ref.alg, int(ref.k))
        allrows, alllabs = evaluate(x)
        reduced, rlabs = evaluate_outer(x, ident)
        for cond in [
            lambda r: True,
            lambda r: r["alg"] == ident[0],
            lambda r: r["k"] == ident[1],
        ]:
            k = key(setting([r for r in allrows if cond(r)])[0])
            k2 = key(setting([r for r in reduced if cond(r)])[0])
            assert k == k2 and np.array_equal(alllabs[k], rlabs[k])
    print(
        "Проверены перестановка признаков, верхняя граница C10 и эквивалентность ускоренного полного перевыбора."
    )


def final():
    for line in (HERE.parent / "v11/SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        assert sha256((HERE.parent / "v11" / name).read_bytes()).hexdigest() == digest
    for section, count in {
        "dev": 24,
        "fresh": 72,
        "native": 72,
        "intensity": 72,
        "grid": 12,
        "decisions": 12,
        "fixed_grid": 12,
        "fixed_groups": 12,
        "B_choices": 120,
        "B_labels": 24,
        "B_screen": 12,
        "B_synthetic": 24,
        "outer": 416,
        "outer_groups": 416,
    }.items():
        assert len(list((OUT / section).glob("*.csv"))) == count, (section, count)
    assert len(list((OUT / "peers").glob("*.npz"))) == 416
    total = 0
    for i in range(1, 13):
        code = f"{i:02}"
        _, c, _ = old.data(code)
        total += len(c)
        y = pd.read_csv(OUT / "labels" / f"{code}.csv")
        b = pd.read_csv(OUT / "decisions" / f"{code}.csv").iloc[0]
        assert len(y) == len(c) and y.source_line.is_unique and y.full.nunique() == b.k
        for mode in ["fixed", "adaptive"]:
            a = pd.read_csv(OUT / "B_labels" / f"{code}_{mode}.csv")
            r = (
                pd.read_csv(OUT / "B_choices" / f"{code}.csv")
                .query("mode==@mode")
                .iloc[0]
            )
            assert (
                len(a) == len(c)
                and a.source_line.equals(y.source_line)
                and a.label.nunique() == r.k
            )
            assert not r.reduced or r.c10 >= 0.90
        for m in old.v.MODELS:
            for j in range(32 if i == 11 else 16):
                token = f"{code}_{m}_{j:02}"
                d = pd.read_csv(OUT / "outer" / f"{token}.csv")
                assert set(d["mode"]) == {"fixed", "k_only", "algorithm_only", "joint"}
                assert d.ari.between(-1, 1).all()
            for j in range(32 if i == 11 else 2):
                token = f"{code}_{m}_{j:02}"
                d = pd.read_csv(OUT / "B_choices" / f"{token}.csv")
                assert set(d["mode"]) == {"fixed", "adaptive"}
        grid = pd.read_csv(OUT / "grid" / f"{code}.csv")
        groups = pd.read_csv(OUT / "groups" / f"{code}.csv")
        assert len(grid) == 22
        for r in grid.itertuples():
            gg = groups[(groups.alg == r.alg) & (groups.k == r.k)]
            assert gg.n.sum() == len(c)
            for l in LEVELS:
                for metric, bound in [("obs", "q"), ("c", "upper")]:
                    assert (
                        abs(
                            getattr(r, metric + str(l))
                            - gg.loc[gg[bound] <= l / 100 + 1e-12, "n"].sum() / len(c)
                        )
                        < 1e-9
                    )
    assert total == 29743
    w = load_workbook(HERE / "TABLES.xlsx", read_only=True)
    assert (
        w["Назначения УИК"].max_row == total + 1
        and w["Б повторы"].max_row == 217
        and w["Повторы структуры"].max_row == 1665
    )
    w.close()
    print(
        "Проверены 72 независимых и 24 разработческих файла, 416 повторов структуры, 108 повторов отбора, 29 743 строки и все контрольные суммы версии 11."
    )


if __name__ == "__main__":
    import sys

    if "--final" in sys.argv:
        final()
    else:
        invariants()
