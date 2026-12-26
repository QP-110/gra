import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spatial_join_v2 import (  # noqa: E402
    clopper_pearson_upper,
    route_candidates,
    select_dual_thresholds,
    select_dual_thresholds_ucb,
    train_calibrator,
)


class Phase2FeaturesTest(unittest.TestCase):
    def test_clopper_pearson_edges_and_monotonicity(self):
        self.assertEqual(clopper_pearson_upper(0, 0), 1.0)
        self.assertEqual(clopper_pearson_upper(3, 3), 1.0)
        self.assertLess(clopper_pearson_upper(0, 20), clopper_pearson_upper(5, 20))

    def test_ucb_thresholds_are_valid(self):
        probs = np.asarray([0.01, 0.02, 0.2, 0.8, 0.95])
        labels = np.asarray([0, 0, 1, 0, 1])
        low, high = select_dual_thresholds_ucb(probs, labels, 0.2, 0.2, delta=0.05)
        self.assertGreaterEqual(low, 0.0)
        self.assertLessEqual(high, 1.0)
        self.assertLess(low, high)

    def test_empirical_and_ucb_accept_full_population_class_denominators(self):
        probs = np.asarray([0.01, 0.02, 0.2, 0.8, 0.95])
        labels = np.asarray([0, 0, 1, 0, 1])
        empirical = select_dual_thresholds(probs, labels, 0.1, 0.1,
                                           total_positive_count=20, total_negative_count=80)
        ucb = select_dual_thresholds_ucb(probs, labels, 0.1, 0.1, delta=0.05,
                                         total_positive_count=20, total_negative_count=80)
        self.assertLessEqual(empirical[0], 0.2)
        self.assertLessEqual(ucb[0], 0.2)
        with self.assertRaises(ValueError):
            select_dual_thresholds_ucb(probs, labels, 0.1, 0.1,
                                       total_positive_count=1, total_negative_count=80)

    def test_overlapping_ucb_bands_safely_route_everything_to_review(self):
        probs = np.asarray([0.1, 0.5, 0.9])
        labels = np.asarray([1, 0, 1])
        low, high = select_dual_thresholds_ucb(probs, labels, 1.0, 1.0, delta=0.5)
        self.assertEqual((low, high), (-1.0, 2.0))
        self.assertEqual(route_candidates(probs, low, high).tolist(), ["review"] * len(probs))

    def test_inductive_pool_is_recorded(self):
        left = np.eye(4, dtype=np.float32)
        right = np.eye(4, dtype=np.float32)
        _, audit = train_calibrator(
            left,
            right,
            {(0, 0)},
            negative_pool_left=left[:2],
            negative_pool_right=right[:2],
            negative_pool_pos_pairs={(0, 0)},
            top_m_neg=1,
            epochs=1,
            dropout=0.0,
            early_stopping=False,
            seed=3,
        )
        self.assertEqual(audit["negative_pool_mode"], "inductive_strict")
        self.assertEqual(audit["negative_pool_left_size"], 2)


if __name__ == "__main__":
    unittest.main()
