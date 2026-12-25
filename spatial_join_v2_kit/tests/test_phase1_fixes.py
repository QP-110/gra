import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from spatial_join_v2.calibrator_v2 import CandidateRecord, train_calibrator
from spatial_join_v2.llm_udf import DeepSeekPairUDF
from spatial_join_v2.routing_v2 import build_pair_features


class Phase1FixesTest(unittest.TestCase):
    def test_raw_features_do_not_contain_calibrated_similarity(self):
        candidate_a = CandidateRecord(0, 0, 0, 0.25, 0.99, 0.0)
        candidate_b = CandidateRecord(0, 0, 0, 0.25, -0.75, 0.0)
        raw_a = build_pair_features(
            [candidate_a], ["item 42"], ["item 42"], use_calibrated_features=False
        )
        raw_b = build_pair_features(
            [candidate_b], ["item 42"], ["item 42"], use_calibrated_features=False
        )
        self.assertEqual(raw_a.shape, (1, 5))
        np.testing.assert_array_equal(raw_a, raw_b)
        self.assertEqual(
            build_pair_features(
                [candidate_a], ["image-a"], ["image-b"], modality="image", use_calibrated_features=False
            ).shape,
            (1, 3),
        )

    def test_dynamic_negative_groups_with_insufficient_right_candidates_are_skipped(self):
        left = np.eye(2, dtype=np.float32)
        right = np.eye(2, dtype=np.float32)
        model, audit = train_calibrator(
            left,
            right,
            {(0, 0)},
            top_m_neg=3,
            epochs=3,
            dropout=0.0,
            early_stopping=False,
            seed=7,
        )
        self.assertIsNotNone(model)
        self.assertGreaterEqual(audit["skipped_insufficient_neg_groups"], 1)
        self.assertEqual(audit["epochs"], 0)

    def test_deepseek_retry_attempts_and_backoff(self):
        udf = DeepSeekPairUDF.__new__(DeepSeekPairUDF)
        udf.max_retries = 3
        udf.model = "test-model"
        calls = []

        class FailingCompletions:
            def create(self, **kwargs):
                calls.append(kwargs)
                raise RuntimeError("temporary failure")

        udf.client = SimpleNamespace(chat=SimpleNamespace(completions=FailingCompletions()))
        with patch("spatial_join_v2.llm_udf.time.sleep") as sleep:
            record = udf._call_one("L", "R", "a", "b")
        self.assertEqual(record["attempts"], 3)
        self.assertEqual(len(calls), 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [0.5, 1.0])


if __name__ == "__main__":
    unittest.main()
