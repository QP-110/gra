import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression

from spatial_join_v2.calibrator_v3 import (
    adaptive_false_negative_parameters,
    adaptive_per_negative_infonce,
    apply_saturation_gate,
    saturation_gate,
)
from spatial_join_v2.protocol_v3 import validate_entity_disjoint, freeze_full_table_predictions_then_score
from spatial_join_v2.routing_v3 import fit_oof_probability_calibrator, fixed_grid_ltt_ucb
from spatial_join_v2.calibrator_v2 import CandidateRecord
from spatial_join_v2.routing_v2 import build_pair_features


def test_adaptive_parameters_only_from_positive_pairs():
    left = np.eye(3, dtype=np.float32)
    right = np.eye(3, dtype=np.float32)
    result = adaptive_false_negative_parameters(left, right, {(0, 0), (1, 1), (2, 2)}, 0.5)
    assert result["positive_similarity_mean"] == pytest.approx(1.0)
    assert result["theta_fn"] == pytest.approx(1.0)
    assert result["tau_fn"] >= 0.02


def test_per_negative_weights_are_monotone_and_loss_finite():
    positive = torch.tensor([2.0])
    negative = torch.tensor([[1.0, 1.0]])
    raw = torch.tensor([[0.0, 0.95]])
    loss, weights = adaptive_per_negative_infonce(positive, negative, raw, 0.8, 0.1)
    assert weights[0, 0] > weights[0, 1]
    assert torch.isfinite(loss)


@pytest.mark.parametrize("best_epoch,delta,expected", [(0, 0.2, False), (2, 0.001, False), (2, 0.01, True)])
def test_saturation_gate(best_epoch, delta, expected):
    result = saturation_gate(0.5, 0.5 + delta, best_epoch, 0.002)
    assert result["calibration_active"] is expected


def test_inactive_gate_uses_raw_vectors_and_raw_pair_features():
    raw = np.asarray([[1.0, 0.0]], dtype=np.float32)
    cal = np.asarray([[0.0, 1.0]], dtype=np.float32)
    assert np.array_equal(apply_saturation_gate(raw, cal, False), raw)
    cand = [CandidateRecord(0, 0, 0, 0.2, 0.99, 0.1)]
    feats = build_pair_features(cand, ["abc"], ["abc"], "text", calibration_active=False)
    assert feats.shape == (1, 5)
    assert feats[0, 0] == pytest.approx(0.2)
    assert 0.99 not in feats[0]


def test_oof_platt_fits_from_training_folds():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(120, 3))
    y = (X[:, 0] + 0.3 * X[:, 1] > 0).astype(int)
    model, audit = fit_oof_probability_calibrator(X, y, LogisticRegression(), "platt", 5, 11)
    p = model.predict_proba(X[:8])[:, 1]
    assert audit["calibration_source"] == "train_fit_out_of_fold"
    assert audit["n_splits"] == 5
    assert np.all((p >= 0) & (p <= 1))


def test_fixed_grid_ucb_no_feasible_points_uses_sentinels():
    p = np.linspace(0.01, 0.99, 50)
    y = np.arange(50) % 2
    tau_l, tau_h = fixed_grid_ltt_ucb(p, y, alpha=0.01, delta=0.05, grid_size=99)
    assert (tau_l, tau_h) == (-1.0, 2.0)


def test_entity_disjoint_validator_reports_all_six_pairs():
    members = {
        "train_fit": {"left_ids": ["a"], "right_ids": ["A"]},
        "train_cal": {"left_ids": ["b"], "right_ids": ["B"]},
        "val_select": {"left_ids": ["c"], "right_ids": ["C"]},
        "test_blind": {"left_ids": ["d"], "right_ids": ["D"]},
    }
    result = validate_entity_disjoint(members)
    assert len(result) == 6
    assert all(v == {"left_intersection": 0, "right_intersection": 0} for v in result.values())
    members["test_blind"]["left_ids"] = ["a"]
    with pytest.raises(ValueError, match="entity overlap"):
        validate_entity_disjoint(members)


def test_full_table_scoring_counts_missed_positives_and_closed_world_negatives(tmp_path):
    truth = tmp_path / "full_positive_pairs.csv"
    truth.write_text("left_id,right_id\nL1,R1\n", encoding="utf-8")
    output = tmp_path / "pred.jsonl"
    scored, hashes = freeze_full_table_predictions_then_score(
        {str(output): [
            {"left_id": "L1", "right_id": "R1", "rank": 0, "route": "review"},
            {"left_id": "L1", "right_id": "R2", "rank": 1, "route": "accept"},
        ]}, truth, ["L1"], ["R1", "R2"], (1, 2))
    result = scored[str(output)]
    assert result["candidate_recall_at_k"] == {"1": 1.0, "2": 1.0}
    assert result["accept_fpr"] == 1.0
    assert result["reject_fnr"] == 0.0
    assert result["prediction_sha256"] == hashes[str(output)]

