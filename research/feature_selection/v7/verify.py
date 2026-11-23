"""Independent release checks and an optional end-to-end replay in a fresh directory."""

import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import load_workbook
import experiment, baseline
from resolution import ROOT, P, MODELS, old, read_data, panels, stage_a, project
from scipy.spatial.distance import cdist


def replay(tables, key):
    with tempfile.TemporaryDirectory() as tmp:
        experiment.ROOT = Path(tmp)
        baseline.ROOT = Path(tmp)
        experiment.prepare(tables, key)
        baseline.run(tables, key)
        for name in ["fixed", "nested"]:
            experiment.run(tables, key, name)
        orig = ROOT / "results" / key
        new = Path(tmp) / "results" / key
        assert json.loads((orig / "lock.json").read_text()) == json.loads(
            (new / "lock.json").read_text()
        )
        files = [
            "grid",
            "screen",
            "hold_summary",
            "all_summary",
            "all_repeats",
            "hold_repeats",
            "groups",
            "points",
            "nested_full",
            "nested_groups_full",
            "nested_points_full",
        ]
        for name in files:

            def load(folder):
                z = pd.read_csv(folder / (name + ".csv")).drop(
                    columns=["seconds"], errors="ignore"
                )
                by = [
                    s
                    for s in [
                        "mode",
                        "spec",
                        "algorithm",
                        "k",
                        "model",
                        "rep",
                        "group",
                        "cluster",
                        "uik",
                        "row",
                    ]
                    if s in z
                ]
                return z.sort_values(by).reset_index(drop=True) if by else z

            pd.testing.assert_frame_equal(load(orig), load(new), check_exact=True)
        print("Точный повтор основных таблиц, включая вложенный выбор:", key)


def check(tables):
    summary = pd.read_csv(ROOT / "SUMMARY.csv", dtype={"id": str})
    v4 = pd.read_csv(ROOT.parent / "v4" / "summary.csv", dtype={"id": str}).set_index(
        "id"
    )
    assert set(summary.id) == set(P["A"] + P["B"]) and summary.id.is_unique
    for r in summary.itertuples():
        out = ROOT / "results" / r.id
        frame, c, p, names = read_data(tables, r.id)
        main = pd.read_csv(out / "primary.csv")
        assert (
            r.n == v4.loc[r.id, "n"] == len(c)
            and len(names) == r.d
            and main.uik.is_unique
        )
        assert list(frame.uik) == list(main.uik) and np.array_equal(
            frame.source_line, main.source_line
        )
        np.testing.assert_allclose(
            main[["p" + str(j + 1) for j in range(r.d)]], p, atol=1e-11
        )
        gs = pd.read_csv(out / "primary_groups.csv").sort_values("cluster")
        md = pd.Index(frame.uik).get_indexer(gs.medoid_uik)
        y = main.group.to_numpy()
        assert min(md) >= 0 and len(gs) == r.k
        np.testing.assert_array_equal(np.bincount(y), gs.n)
        x = project(p, r.spec)
        D = cdist(x, x[md], "cityblock") / 2
        np.testing.assert_allclose(D.min(1), D[np.arange(r.n), y])
        np.testing.assert_allclose(main.own, 0.5 * abs(p - p[md[y]]).sum(1))
        features = pd.read_csv(out / "features.csv")
        assert len(features) == r.d and features.j.tolist() == list(range(1, r.d + 1))
        assert features["основание"].str.len().min() > 0
        conf = pd.read_csv(out / "all_repeats.csv")
        outer = pd.read_csv(out / ("nested_" + r.spec + ".csv"))
        for m in MODELS:
            x = conf[
                (conf.spec == r.spec)
                & (conf.algorithm == r.algorithm)
                & (conf.k == r.k)
                & (conf.model == m)
            ]
            assert x.rep.nunique() == P["fixed_repeats"] and np.isclose(
                x.ari.mean(), getattr(r, m)
            )
            xx = outer[outer.model == m]
            assert xx.rep.nunique() == P["outer_repeats"] and np.isclose(
                xx.ari.mean(), getattr(r, "outer_" + m)
            )
            assert set(xx.k) <= set(P["k"]) and set(xx.algorithm) <= set(
                P["algorithms"]
            )
        # Full-profile v5 labels are historical only on the three development arrays.
        if r.id in P["A"]:
            labels = pd.read_csv(out / "points.csv")
            old_labels = labels[
                (labels.spec == "full")
                & (labels.algorithm == "v5_" + r.v5_algorithm)
                & (labels.k == r.v5_k)
            ].group
            hist = pd.read_csv(old.ROOT / "results" / r.id / "primary.csv")
            assert np.array_equal(old_labels.to_numpy(), hist.cluster)
    evidence = pd.read_csv(ROOT / "development_7_1" / "STATUS.csv", dtype={"id": str})
    assert set(evidence.id) == set(summary.id) and evidence.id.is_unique
    for row in evidence.itertuples():
        r = summary.loc[summary.id == row.id].iloc[0]
        file = "nested_" + r.spec + ".csv"
        second = pd.read_csv(ROOT / "development_7_1" / "results" / row.id / file)
        first = pd.read_csv(ROOT / "results" / row.id / file)
        for model in MODELS:
            fresh = second.loc[second.model == model]
            assert fresh.rep.nunique() == P["outer_repeats"]
            assert np.isclose(fresh.ari.mean(), getattr(row, model + "_series2"))
            pooled = pd.concat([fresh, first.loc[first.model == model]])
            assert np.isclose(pooled.ari.mean(), getattr(row, model + "_pooled"))
    wb = load_workbook(ROOT / "TABLES.xlsx", read_only=True)
    assert wb["Статус 7.1"].max_row == len(evidence) + 1
    assert (
        wb["Основные метки"].max_row == summary.n.sum() + 1
        and wb["Признаки"].max_row == summary.d.sum() + 1
    )
    wb.close()
    print(
        f"Проверены 12 массивов, {summary.n.sum()} меток, {summary.d.sum()} решений по признакам и обе серии устойчивости."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tables")
    ap.add_argument("--replay")
    args = ap.parse_args()
    if args.replay:
        replay(args.tables, args.replay)
    else:
        check(args.tables)
