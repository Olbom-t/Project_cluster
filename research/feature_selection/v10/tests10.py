import unittest
import numpy as np
from scipy.stats import t
from experiments import *
from metrics10 import CRIT
from search10 import Proxy, direct_screen, diverse


class Verification(unittest.TestCase):
    def test_group_bounds(self):
        c, _, _ = synth(1, 99)
        p = stage_a.shares(c[:64])
        y = np.r_[np.zeros(33, int), np.ones(30, int), 2]
        o = ordered(p)
        g = geometry(o, y, 3, True)
        D = dist(p)
        for group in (0, 1):
            ids = np.where(y == group)[0]

            def q(ids):
                a, b = np.triu_indices(len(ids), 1)
                return np.quantile(D[ids[a], ids[b]], 0.95)

            cuts = [q(ids[o[3][ids] != b]) for b in range(8)]
            upper = min(1, q(ids) + t.ppf(1 - 0.05 / 3, 7) * np.sqrt(7) * np.std(cuts))
            np.testing.assert_allclose(g["groups"][group, 2], upper, atol=1e-12)
        self.assertTrue(np.isnan(g["groups"][2, 2]))
        self.assertTrue(0 <= g["c5"] <= g["c10"] <= g["c15"] <= g["c20"] < 1)
        a, b = np.triu_indices(len(y), 1)
        for i, vv in enumerate(g["jq"]):
            np.testing.assert_allclose(
                vv,
                np.quantile(
                    D[a, b][(y[a] == y[b]) & (o[3][a] != i) & (o[3][b] != i)], 0.95
                ),
            )

    def test_dynamic_program(self):
        c = synth(1, 30)[0][:90]
        proxy = Proxy(c, 192)
        bits = atom(c.shape[1])
        direct_screen(proxy, bits)
        for s, y in proxy.scores.copy().items():
            del proxy.scores[s]
            proxy.eval([s])
            np.testing.assert_allclose(proxy.scores[s], y, atol=1e-10)

    def test_closure_and_full_class(self):
        self.assertEqual(len(historical(14)), 14)
        self.assertEqual(len(children((2, 8), 4)), 2)
        self.assertEqual(len(children((16, 32, 5828, 10507), 14)), 6)
        c = synth(4, 90)[0]
        checked, short, _ = search(c)
        self.assertEqual(len(checked), 28)
        self.assertTrue(short <= checked)
        tr = Trial(c)
        b, win, _, lines = tr.run()
        self.assertEqual(set(r["k"] for r in tr.stage(tr.bits)), set(KS))
        self.assertEqual(
            {r["alg"] for r in tr.stage(tr.bits)}, {"medoids", "hierarchy"}
        )
        for dr in ("cluster", "geometry"):
            self.assertEqual(rowkey(win["fixed", dr])[1:], rowkey(b)[1:])
        for r in win.values():
            yy = tr.full(r)["y"]
            self.assertEqual(len(yy), len(c))
            self.assertEqual(len(np.unique(yy)), r["k"])

    def test_local_validation_is_executed_for_a_reduction(self):
        # Software fixture with exactly duplicated ballot columns and clear types.
        # It is intentionally distinct from the independent experimental series.
        counts = np.repeat(
            np.array(
                [
                    [500000, 500000, 100000, 100000, 200000],
                    [100000, 100000, 500000, 500000, 200000],
                    [200000, 200000, 100000, 100000, 800000],
                ]
            ),
            60,
            axis=0,
        )
        tr = Trial(counts)
        _, wins, _, checks = tr.run()
        for mode in ("fixed", "adaptive"):
            winner = wins[mode, "geometry"]["s"]
            self.assertLess(coords(winner, tr.d), tr.d - 1)
            direct = children(winner, tr.d)
            self.assertTrue(direct)
            checked = {r["spec"] for r in checks if r["mode"] == mode}
            self.assertTrue({name(s) for s in direct} <= checked)
            self.assertTrue(
                any(
                    m == mode and dr == "geometry" and s == name(winner)
                    for m, dr, s, _ in tr.local
                )
            )

    def test_seeds(self):
        old = sample(9, 0)[0]
        c = synth(1, 0)[0]
        self.assertFalse(np.array_equal(c, old))
        self.assertFalse(np.array_equal(c, synth(1, 1)[0]))
        np.testing.assert_array_equal(c, synth(1, 0)[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
