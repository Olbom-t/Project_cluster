import unittest
from fractions import Fraction
from method11 import *
from independent import generate


class Tests(unittest.TestCase):
    def test_rational_tv_and_exact_copy(self):
        c, _, b = generate(2, 0)
        s = truth_state(c.shape[1], b)
        F = exact_matrix(c, atom(c.shape[1]))
        D = exact_matrix(c, s)
        self.assertEqual(losses(c, s)["nummax"], 0)
        np.testing.assert_array_equal(F, D)
        for i, j in [(2, 9), (0, 45), (17, 22)]:
            val = (
                sum(
                    abs(
                        Fraction(int(a), int(c[i].sum()))
                        - Fraction(int(b), int(c[j].sum()))
                    )
                    for a, b in zip(c[i], c[j])
                )
                / 2
            )
            self.assertEqual(F[i, j], float(val))
        for (k, (a, _)), (_, (b, _)) in zip(
            v.fit_grid(F, KS), v.fit_grid(D.copy(), KS)
        ):
            np.testing.assert_array_equal(a, b)

    def test_perturb_once(self):
        c, _, b = generate(2, 0)
        s = truth_state(c.shape[1], b)
        for m in v.MODELS:
            x = draw(c, 99317, m)
            self.assertTrue(np.any(counts(x, s) != counts(c, s)))
            self.assertGreater(losses(x, s)["nummax"], 0)
            np.testing.assert_array_equal(counts(x, s).sum(1), x.sum(1))

    def test_max_beats_percentile(self):
        c = np.tile([20, 20, 20, 40], (500, 1))
        c[0] = [39, 1, 20, 40]
        a = losses(c, (3, 4, 8))
        self.assertEqual(a["loss99"], 0)
        self.assertGreater(a["maxloss"], 0.02)

    def test_invariance(self):
        c, _, _ = generate(4, 0)
        ids = list("abcd")
        perm = np.array([3, 0, 2, 1])
        a = Pipeline(c, ids)
        b = Pipeline(c[:, perm], [ids[i] for i in perm])
        A = a.run()
        B = b.run()
        for mode, k in A.items():
            kk = B[mode]
            self.assertEqual(a.external(k[0]), remap(b.external(kk[0]), perm))
            self.assertEqual(k[1:], kk[1:])
            np.testing.assert_array_equal(a.full(k)["y"], b.full(kk)["y"])

    def test_status(self):
        for value, expected in [(0.0, "NI"), (-0.05, "harm")]:
            st, _, _, _ = status(np.full((2, 12, 2), value), 2, 12)
            self.assertEqual(st, expected)
        self.assertEqual(status(np.full((2, 12, 2), -0.02), 2, 12)[0], "uncertain")
        x = np.zeros((2, 12, 2))
        x[1, :, 0] = np.resize([-0.3, 0.25], 12)
        self.assertEqual(status(x, 8, 12)[0], "uncertain")

    def test_limits(self):
        with self.assertRaises(ValueError):
            validate(np.full((60, 2), 2**31))


if __name__ == "__main__":
    unittest.main(verbosity=2)
