import unittest
import numpy as np
from hydraulic import contrast, evaluate, load


class TestRig(unittest.TestCase):
    def test_contrast(self):
        # Extra healthy cycles in group 0 must not change its weight.
        result = contrast(
            np.array([6, 6, 5, 8, 5, 99]),
            np.array([0, 0, 2, 0, 2, 0]),
            np.array([0, 0, 0, 1, 1, 2]),
        )
        self.assertEqual(result["pairs"], 2)
        self.assertAlmostEqual(result["mean"], 2)

    def test_no_overlap(self):
        with self.assertRaises(ValueError):
            contrast(np.array([1, 2]), np.array([0, 2]), np.array([0, 1]))

    def test_pipeline(self):
        x, y, g, stable = load()
        self.assertEqual(x.shape, (2205, 15))
        np.testing.assert_allclose(x[:, 0], x[:, 3:].mean(axis=1))
        report, probabilities, fold = evaluate(x, y, g)
        for group in np.unique(g):
            self.assertEqual(len(set(fold[g == group])), 1)
        for p in probabilities.values():
            np.testing.assert_allclose(p.sum(axis=1), 1)
        self.assertGreater(report["binned"]["macro_f1"], 0.89)
        self.assertEqual(contrast(x[stable, 0], y[stable], g[stable])["pairs"], 48)
