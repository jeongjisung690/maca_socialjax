import unittest

from . import require_local_diagnostics
require_local_diagnostics()

import numpy as np

from ..diagnostics.validate_legacy_angle_residence import (
    bootstrap_indices, comparator_weights, persistent_cleaning_label, ratio_stat, reliable_high,
    residence_candidates,
)


class LegacyAngleResidenceTests(unittest.TestCase):
    def test_shared_endpoints_align_physical_times_after_both_warmups(self):
        from ..diagnostics.compare_legacy_window_sizes import shared_end_indices
        short, long = shared_end_indices(10,100,1000)
        np.testing.assert_array_equal((short+1)*10, [500,600,700,800,900,1000])
        np.testing.assert_array_equal((long+1)*100, (short+1)*10)
    def test_behavior_label_resolution_is_independent_of_gradient_windows(self):
        raw = np.zeros((1, 1000, 3))
        raw[0, np.arange(8)*100, 0] = 1
        np.testing.assert_array_equal(persistent_cleaning_label(raw, 100), [[1, 0, 0]])
        np.testing.assert_array_equal(persistent_cleaning_label(raw, 10), [[0, 0, 0]])
    def test_history_resets_requires_warmup_and_current_membership(self):
        high = np.array([[[1], [1], [1], [0]], [[0], [0], [1], [1]]], bool)
        chosen, eligible, rate = residence_candidates(high, np.ones_like(high), 3, .6)
        np.testing.assert_array_equal(chosen[:, :, 0], [[0, 0, 1, 0], [0, 0, 0, 1]])
        self.assertFalse(eligible[:, :2].any())
        self.assertAlmostEqual(rate[0, 3, 0], 2/3)

    def test_missing_windows_are_not_zero_residence_or_shortened_histories(self):
        high = np.ones((1, 4, 1), bool)
        valid = high.copy(); valid[:, 1] = False
        chosen, eligible, rate = residence_candidates(high, valid, 3, .8)
        self.assertFalse(chosen.any())
        self.assertFalse(eligible.any())
        self.assertTrue(np.isnan(rate).all())

    def test_equal_angles_small_norms_and_small_spread_abstain(self):
        norms = np.ones((1, 1, 3))
        for cos in (np.ones_like(norms)*.5, np.cos(np.deg2rad([[[60, 61, 62]]]))):
            _, valid, high = reliable_high(cos, norms, norms)
            self.assertFalse(valid.any())
            self.assertFalse(high.any())
        cos = np.cos(np.deg2rad([[[20, 80, 150]]]))
        _, valid, high = reliable_high(cos, norms*1e-15, norms)
        self.assertFalse(valid.any())
        self.assertFalse(high.any())

    def test_tiny_relative_norm_excludes_extreme_angle(self):
        angle = np.array([[[20, 30, 80, 170.]]])
        norms = np.array([[[1, 1, 1, 1e-5]]])
        _, valid, high = reliable_high(np.cos(np.deg2rad(angle)), norms, np.ones_like(norms))
        np.testing.assert_array_equal(valid, [[[1, 1, 1, 0]]])
        np.testing.assert_array_equal(high, [[[0, 0, 1, 0]]])

    def test_same_budget_comparators_retain_counts_and_times(self):
        selected = np.array([[[0, 1, 0, 0], [0, 0, 0, 0]]], bool)
        eligible = np.ones_like(selected)
        high = np.array([[[0, 1, 1, 0], [1, 0, 0, 1]]], bool)
        angle = np.array([[[20, 80, 140, 30], [100, 20, 10, 120]]])
        weights = comparator_weights(selected, eligible, high, angle)
        for name in ('current_angle_same_budget', 'random_eligible_same_budget', 'random_current_high_same_budget'):
            np.testing.assert_allclose(weights[name].sum(-1), selected.sum(-1))
        np.testing.assert_array_equal(weights['current_angle_same_budget'][0, 0], [0, 0, 1, 0])
        np.testing.assert_allclose(weights['random_current_high_same_budget'][0, 0], [0, .5, .5, 0])

    def test_batch_bootstrap_keeps_collection_members_together(self):
        index = bootstrap_indices(8, 4)
        for row in index[:10]:
            for group in row.reshape(2, 4):
                np.testing.assert_array_equal(group, group[0]+np.arange(4))
                self.assertEqual(group[0] % 4, 0)
        stat, _ = ratio_stat(np.ones(8), np.ones(8)*2, index)
        self.assertEqual(stat['value'], .5)
        np.testing.assert_allclose(stat['interval95'], [.5, .5])


if __name__ == '__main__':
    unittest.main()
