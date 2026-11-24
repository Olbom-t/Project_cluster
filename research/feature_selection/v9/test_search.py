import unittest
import pandas as pd
import numpy as np
from search import atom, project, dist, coords, parts, expand, name
from selection9 import run
from pool_check import shared
from generators import sample


class TestSearch(unittest.TestCase):
    def test_deformation(self):
        p = np.random.default_rng(738).dirichlet(np.ones(6), 36)
        delta = p[::2] - p[1::2]
        for rep in [(1, 4, 8), (3, 12, 48), (1, 6, 8, 48), (3, 12)]:
            x = project(p, rep)
            loss = 0.5 * (abs(delta).sum(1) - abs(x[::2] - x[1::2]).sum(1))
            missing = [j for j in range(6) if not any(mask >> j & 1 for mask in rep)]
            identity = 0.5 * abs(delta[:, missing]).sum(1)
            for mask in rep:
                d = delta[:, [j for j in range(6) if mask >> j & 1]]
                identity += np.minimum(
                    np.maximum(d, 0).sum(1), np.maximum(-d, 0).sum(1)
                )
            np.testing.assert_allclose(loss, identity, atol=1e-12)
        self.assertEqual(coords((1, 2, 4, 8, 16), 6), 5)
        self.assertEqual(coords((3, 12, 48), 6), 2)

    def test_partitions(self):
        for d, bell in [(4, 15), (5, 52), (6, 203)]:
            z = list(parts(atom(d)))
            self.assertEqual(len(set(z)), bell)
            self.assertEqual(len(z), bell)
            for blocks in z:
                self.assertEqual(sum(blocks), (1 << d) - 1)

    def test_replay_small(self):
        c, _, _ = sample(2, 0)
        z = run(c, export_curve=False)
        self.assertEqual(len(z["decisions"]), 8)
        for r in z["decisions"].itertuples():
            self.assertLessEqual(r.k, z["base"][2])
            y = z["labels"][r.s, r.alg, r.k]
            self.assertEqual(len(y), len(c))
            self.assertEqual(len(np.unique(y)), r.k)
        b = z["metrics"].copy()
        f = z["finals"].copy()
        b["s"] = b.s.map(name)
        f["s"] = f.s.map(name)
        geo = shared(b, f, atom(4), "adaptive", "geometry")
        cl = shared(b, f, atom(4), "adaptive", "cluster")
        self.assertLessEqual(cl.dim, geo.dim)

    def test_two_coordinates(self):
        c, _, _ = sample(1, 0)
        b = np.column_stack([c[:, 0], c[:, 1:].sum(1)])
        r = run(b, export_curve=False)
        self.assertTrue(r["decisions"].s.map(lambda s: s == atom(2)).all())

    def test_invalid(self):
        c, _, _ = sample(1, 0)
        c[0] = 0
        with self.assertRaises(ValueError):
            run(c)


if __name__ == "__main__":
    unittest.main(verbosity=2)
