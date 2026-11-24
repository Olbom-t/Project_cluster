import hashlib, json, tempfile, unittest, subprocess, sys
from pathlib import Path
import pandas as pd
import numpy as np
from openpyxl import load_workbook
from synthetic import generate
from method import ROOT, candidates, dist, stage_a, select_features, selection
from validate import load_input


class CoreTest(unittest.TestCase):
    def test_exact_split(self):
        c, y = generate(2, 0)
        v = c[:, -2:].sum(1)
        c = np.column_stack([2 * c[:, :-2], v, v])
        p = stage_a.shares(c)
        np.testing.assert_allclose(dist(p), dist(p, "pool_3.4"), atol=1e-13)
        self.assertEqual(candidates(c).iloc[0].spec, "pool_3.4")

    def test_generator_and_seeds(self):
        for sc in range(1, 9):
            c, _ = generate(sc, 0)
            self.assertTrue(np.all(c >= 0))
            self.assertGreaterEqual(c.sum(1).min(), 80)
            np.testing.assert_array_equal(c, generate(sc, 0)[0])
            np.testing.assert_allclose(stage_a.shares(c).sum(1), 1)
        c, _ = generate(2, 0)
        ident = selection(c)
        self.assertEqual(select_features(c, ident)[0], "pool_3.4")

    def test_manifest_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            c, _ = generate(5, 0)
            c = np.vstack([c, np.zeros(c.shape[1], int)])
            names = ["A", "Б", "C", "Г"]
            df = pd.DataFrame(c, columns=names)
            df["ID"] = [f"{i:04}" for i in range(len(c))]
            df["V"] = c.sum(1)
            path = td / "данные.csv"
            df.to_csv(path, sep=";", index=False, encoding="cp1251")
            m = dict(
                file=str(path),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                encoding="cp1251",
                id="ID",
                valid="V",
                votes=names,
            )
            ids, arr, exc = load_input(m)
            np.testing.assert_array_equal(arr, c[:-1])
            self.assertEqual(ids.id.iloc[0], "0000")
            self.assertEqual(len(exc), 1)
            with self.assertRaises(ValueError):
                load_input(dict(m, sha256="wrong"))
            with self.assertRaises(ValueError):
                load_input(dict(m, votes=["A", "A"]))
            file = td / "manifest.json"
            file.write_text(json.dumps(dict(theta=None, files=[m])), encoding="utf-8")
            out = td / "results"
            subprocess.run(
                [sys.executable, str(ROOT / "validate.py"), str(file), str(out)],
                check=True,
            )
            forbidden = td / "forbidden"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "validate.py"),
                    str(file),
                    str(forbidden),
                    "--confirm-eight",
                ],
                capture_output=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertFalse(forbidden.exists())
            result = json.loads((out / "batch.json").read_text())[0]
            self.assertTrue(result["technical"])
            self.assertFalse(result["typology_supported"])
            book = load_workbook(out / "01" / "tables.xlsx", read_only=True)
            self.assertEqual(book["assignments"].max_row, len(c))
            self.assertEqual(book["outer"].max_row, 33)
            book.close()
            obs = pd.read_csv(out / "01" / "assignments.csv", dtype={"id": str})
            self.assertEqual(obs.id.tolist(), ids.id.tolist())
            self.assertEqual(obs.group.nunique(), result["k"])
            bad = pd.concat([df.iloc[:1], df])
            bad.to_csv(path, sep=";", index=False, encoding="cp1251")
            with self.assertRaises(ValueError):
                load_input(
                    dict(m, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
