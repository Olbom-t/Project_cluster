"""Unit tests for distances, clustering, uncertainty and eligibility."""

import unittest
import numpy as np
from scipy.spatial.distance import pdist, squareform
from sklearn.metrics import adjusted_rand_score
from resolution import (
    KS,
    assign,
    choose,
    dist,
    fit_grid,
    old,
    overlap,
    panels,
    peerweak,
    project,
)


class MethodTest(unittest.TestCase):
    def test_assignments_and_reference(self):
        p = np.random.default_rng(42).dirichlet(np.ones(4), 101)
        D = dist(p)
        for (alg, k), (y, md) in fit_grid(D, [3, 8, 20]):
            self.assertEqual(len(np.unique(y)), k)
            np.testing.assert_allclose(D[np.arange(len(y)), md[y]], D[:, md].min(1))
            if alg == "hierarchy":
                ref, _ = old.fit(D, k, alg)
                self.assertAlmostEqual(adjusted_rand_score(y, ref), 1.0)

    def test_overlap_with_split_and_singletons(self):
        y = np.array([0, 0, 1, 1, 2])
        z = np.array([0, 0, 0, 1, 2])
        ari, pj, J = overlap(y, z)
        self.assertAlmostEqual(ari, adjusted_rand_score(y, z))
        self.assertTrue(np.isnan(pj[-1]))
        self.assertAlmostEqual(peerweak(np.array([pj])), 0.6)
        for i in range(4):
            a = set(np.flatnonzero(y == y[i])) - {i}
            b = set(np.flatnonzero(z == z[i])) - {i}
            self.assertAlmostEqual(pj[i], len(a & b) / len(a | b))

    def test_no_size_cap_and_compromise(self):
        ids = [("medoids", 3), ("hierarchy", 8)]
        rows = [(0.03, 0.03, 0.9), (0.12, 0.24, 0.25)]
        jack = np.repeat(np.array([[0.03], [0.12]]), 8, axis=1)
        ari = np.full((2, 2, 32), 0.8)
        J = np.full_like(ari, 0.9)
        peer = np.ones((2, 2, 32, 16))
        winners, table = choose(rows, jack, ari, J, peer, 0.20, ids)
        self.assertEqual(winners["balanced"], ids[0])
        self.assertEqual(table.violations.tolist(), [0, 1])
        bad_w, bad = choose(rows, jack, ari, J * 0, peer * 0, 0.20, ids)
        self.assertGreater(bad.violations.min(), 0)
        self.assertEqual(bad_w["balanced"], ids[0])

    def test_panels_and_composition(self):
        tr, te = panels(1800)
        self.assertEqual(len(set(tr) & set(te)), 0)
        tr2, _ = panels(1800)
        np.testing.assert_array_equal(tr, tr2)
        p = np.array([[0.1, 0.25, 0.65], [0.2, 0.35, 0.45]])
        self.assertAlmostEqual(dist(p, "drop_1")[0, 1], 0.15)
        np.testing.assert_allclose(project(p, "pool_1.3").sum(1), 1)


if __name__ == "__main__":
    unittest.main()
