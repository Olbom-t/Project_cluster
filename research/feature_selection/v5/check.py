"""Independent checks of coverage, distances, evidence tables and workbook."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from scipy.spatial.distance import cdist
from engine import FILES, ROOT, read_file


def main(tables):
    total = 0
    for key, name in FILES.items():
        out = ROOT / "results" / key
        file = tables / name
        recorded = json.loads(
            (ROOT.parent / "v4" / "results" / key / "input.json").read_text()
        )
        assert hashlib.sha256(file.read_bytes()).hexdigest() == recorded["sha256"]
        frame, c, p, names = read_file(file)
        points = pd.read_csv(out / "primary.csv")
        groups = pd.read_csv(out / "primary_groups.csv").sort_values("cluster")
        decision = pd.read_csv(out / "decisions.csv")
        cfg = json.loads((out / "primary.json").read_text())
        assert (
            cfg["primary"] == "full"
            and decision.primary.sum() == 1
            and decision.loc[decision.primary, "spec"].item() == cfg["primary"]
        )
        assert points.source_line.is_unique and points.uik.is_unique
        assert np.array_equal(frame.source_line, points.source_line) and np.array_equal(
            frame.uik, points.uik
        )
        labels = points.cluster.to_numpy()
        assert np.array_equal(groups.cluster, np.arange(cfg["k"]))
        assert np.array_equal(np.bincount(labels), groups.n)
        ix = groups.medoid.to_numpy()
        assert np.array_equal(frame.uik.to_numpy()[ix], groups.medoid_uik)
        original = points[["p" + str(j + 1) for j in range(len(names))]].to_numpy()
        assert np.allclose(original, p, atol=1e-11) and np.allclose(original.sum(1), 1)
        assert np.array_equal(points.valid_votes, c.sum(1))
        D = cdist(p, p[ix], metric="cityblock") * 0.5
        own = D[np.arange(len(p)), labels]
        assert np.allclose(own, D.min(1)) and np.allclose(own, points.own)
        D[np.arange(len(p)), labels] = np.inf
        assert np.allclose(D.min(1) - own, points.gap)
        for phase, reps in [("hold", (24, 12)), ("all", (32, 16))]:
            results = pd.read_csv(out / (phase + "_repeats.csv"))
            comparison = pd.read_csv(out / (phase + "_comparison.csv")).set_index(
                "spec"
            )
            for model, num in zip(["hyper", "multi"], reps):
                pivot = results[results.model == model].pivot(
                    index="rep", columns="spec", values="ari"
                )
                assert len(pivot) == num and pivot.notna().all().all()
                assert np.allclose(
                    comparison.loc[pivot.columns, model + "_ari"], pivot.mean()
                )
                assert np.allclose(
                    comparison.loc[pivot.columns, model + "_delta"],
                    pivot.subtract(pivot.full, axis=0).mean(),
                    atol=1e-9,
                )
        assert len(pd.read_csv(out / "features.csv")) == len(names)
        prev = pd.read_csv(ROOT.parent / "v4" / "results" / key / "assignments.csv")
        assert np.array_equal(points.strict_v4.fillna(-1), prev.final.fillna(-1))
        total += len(points)
    wb = load_workbook(ROOT / "TABLES.xlsx", read_only=True)
    for sheet, rows in [
        ("Признаки", 32),
        ("Метки УИК", total),
        ("Основные типы", 63),
        ("Решения", 12),
    ]:
        assert wb[sheet].max_row == rows + 1
    wb.close()
    assert total == 6998
    print(
        f"Проверены {total} назначений, исходные доли, ближайшие медоиды, 32 признака, 63 группы, повторы и книга."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tables", type=Path)
    main(parser.parse_args().tables)
