"""Regression and integrity checks; runs with the audited precinct tables."""

import sys, json
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.spatial.distance import squareform
from sklearn.metrics import adjusted_rand_score
from openpyxl import load_workbook
from model import KEYS, ROOT, path, read, old, distributions, raw_cut, draw, project
from isolate import intervention


def test_math():
    y = np.array([0, 0, 1, 1, 2])
    z = np.array([1, 1, 0, 0, 2])
    ari, ok, pj, j = distributions(y, z)
    assert (
        ari == 1
        and ok.all()
        and np.all(pj[:4] == 1)
        and np.isnan(pj[4])
        and np.all(j == 1)
    )
    z = np.array([0, 0, 0, 1, 1])
    _, _, pj, _ = distributions(y, z)
    for i in range(len(y)):
        a = set(np.flatnonzero(y == y[i])) - {i}
        b = set(np.flatnonzero(z == z[i])) - {i}
        assert np.isclose(pj[i], len(a & b) / len(a | b))
    c = np.array([[1, 0, 0], [0, 1, 8], [8, 2, 5], [8, 2, 5], [4, 3, 2], [1, 6, 3]])
    p = c / c.sum(1)[:, None]
    q = p.copy()
    q[2] = [1, 0, 0]
    D = old.dist(p)
    L = linkage(squareform(D), method="average")
    for k in [2, 3, 4]:
        assert (
            adjusted_rand_score(
                raw_cut(L, len(c), k), cut_tree(L, n_clusters=k).ravel()
            )
            == 1
        )
    for model in ["hyper", "multi"]:
        z = draw(c, 1457, model)
        assert np.all(z.sum(1) == np.maximum(1, np.rint(0.95 * c.sum(1))))
        assert np.all(z[c == 0] == 0)
    only, rest, missing = intervention(p, q, 0)
    assert missing[2] and np.allclose(rest.sum(1), 1) and np.allclose(only.sum(1), 1)
    assert np.allclose(np.abs(only - p).sum(1) / 2, np.abs(q[:, 0] - p[:, 0]))
    assert np.allclose(rest[:, 0], p[:, 0])
    delta = p[0] - p[2]
    assert np.isclose(
        D[0, 2] - old.dist(project(p, "pool_1.2"))[0, 2],
        min(np.maximum(delta[:2], 0).sum(), np.maximum(-delta[:2], 0).sum()),
    )


def check_series(tables):
    totals = []
    for key in KEYS:
        out = path(key)
        f, c, p, names = read(tables, key)
        primary = pd.read_csv(out / "primary.csv")
        assert primary.uik.tolist() == f.uik.tolist() and primary.uik.is_unique
        assert np.allclose(primary[["p" + str(i + 1) for i in range(len(names))]], p)
        R = pd.read_csv(out / "v5_replay.csv")
        assert len(R) == 48 and R.abs_error.max() < 1e-10
        ds = pd.read_csv(out / "feature_folds.csv")
        assert len(ds) == len(names) * 3 * 3 * 2
        assert len(pd.read_csv(out / "features.csv")) == len(names) * 3 * 2
        for phase, n in [("hold", 32), ("all", 24)]:
            summaries = pd.read_csv(out / (phase + "_summary.csv"))
            reps = pd.read_csv(out / (phase + "_repeats.csv"))
            for row in summaries.itertuples():
                for model in ["hyper", "multi"]:
                    x = reps[
                        (reps.spec == row.spec)
                        & (reps.algorithm == row.algorithm)
                        & (reps.k == row.k)
                        & (reps.model == model)
                    ]
                    assert (
                        len(x) == n
                        and x.rep.nunique() == n
                        and np.isclose(x.ari.mean(), getattr(row, model))
                    )
        gs = pd.read_csv(out / "primary_groups.csv").sort_values("cluster")
        assert np.array_equal(np.bincount(primary.group), gs.n)
        dd = (
            np.abs(
                p[:, None, :]
                - p[pd.Index(f.uik).get_indexer(gs.medoid_uik)][None, :, :]
            ).sum(2)
            / 2
        )
        assert np.allclose(dd[np.arange(len(p)), primary.group], primary.own_full_TV)
        totals.append(len(f))
    wb = load_workbook(ROOT / "TABLES.xlsx", read_only=True)
    assert totals == [1834, 2614, 2550]
    assert (
        wb["Назначения"].max_row == sum(totals) + 1
        and wb["Признаки"].max_row == 32 * 6 + 1
    )
    wb.close()
    print(
        "Проверены 6998 меток, 144 исторических повтора, 32 признака × 6 сравнений и контрольные таблицы."
    )


if __name__ == "__main__":
    test_math()
    check_series(sys.argv[1])
