import unittest

from . import require_local_diagnostics
require_local_diagnostics()

import numpy as np
from scipy.stats import spearmanr

from ..diagnostics.analyze_episode_conflict_fairness import (
    association, gini, jain, randomized_ID_reference, rank_correlations,
)


class EpisodeConflictFairnessTests(unittest.TestCase):
    def test_concentration_endpoints_and_undefined_zero_total(self):
        np.testing.assert_allclose(gini([[1, 1, 1, 1], [4, 0, 0, 0]]), [0, .75])
        np.testing.assert_allclose(jain([[1, 1, 1, 1], [4, 0, 0, 0]]), [1, .25])
        self.assertTrue(np.isnan(gini([0, 0])))
        self.assertTrue(np.isnan(jain([0, 0])))

    def test_rank_correlation_matches_scipy_with_ties_and_bootstrap(self):
        x = np.array([1, 2, 2, 5, 7, 9.])
        y = np.array([6, 4, 5, 3, 3, 1.])
        expected = spearmanr(x, y).statistic
        self.assertAlmostEqual(rank_correlations(x[None], y[None])[0], expected)
        result = association(x, y, repeats=200)
        self.assertAlmostEqual(result['rho'], expected)
        self.assertEqual(result['episodes'], 6)
        self.assertLessEqual(result['interval95'][0], result['interval95'][1])

    def test_partial_rank_correlation_matches_residual_regression(self):
        from scipy.stats import rankdata
        x, y, z = np.array([[4, 1, 8, 2, 6, 3], [5, 2, 7, 4, 1, 3], [1, 2, 3, 4, 5, 6.]])
        design = np.column_stack([np.ones(len(z)), rankdata(z)])
        rx, ry = rankdata(x), rankdata(y)
        ex = rx-design@np.linalg.lstsq(design, rx, rcond=None)[0]
        ey = ry-design@np.linalg.lstsq(design, ry, rcond=None)[0]
        self.assertAlmostEqual(rank_correlations(x[None], y[None], z[None])[0], np.corrcoef(ex, ey)[0, 1])

    def test_random_reference_retains_each_windows_total(self):
        mean, std = randomized_ID_reference(np.ones((10, 7), bool), draws=128)
        self.assertEqual((mean, std), (0, 0))
        conflicts = np.zeros((10, 7), bool)
        conflicts[:, 0] = True
        mean, std = randomized_ID_reference(conflicts, draws=1024)
        self.assertGreater(mean, 0)
        self.assertLess(mean, gini(conflicts.sum(0)))
        self.assertGreater(std, 0)
        self.assertTrue(np.isnan(randomized_ID_reference(np.zeros((10, 7), bool))[0]))


if __name__ == '__main__':
    unittest.main()
