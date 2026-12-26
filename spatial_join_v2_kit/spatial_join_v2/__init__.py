"""Spatial Join v2: Multimodal (Text / Image / Video) Spatial Calibration + Calibrated Dual-Threshold Routing + LLM/VLM Pair-UDF."""

from .embeddings import encode_frozen, encode_images_clip, encode_videos_clip, encode_modality
from .calibrator_v2 import ResidualCalibratorV2, train_calibrator, apply_calibrator, generate_candidates
from .routing_v2 import (
    build_pair_features,
    fit_calibrated_scorer,
    compute_ece,
    select_dual_thresholds,
    clopper_pearson_upper,
    select_dual_thresholds_ucb,
    route_candidates,
)
from .llm_udf import DeepSeekPairUDF, VisionPairUDF, MockPairUDF
from .metrics import evaluate_predictions, save_audit_json
from .calibrator_v3 import (
    adaptive_false_negative_parameters,
    adaptive_per_negative_infonce,
    saturation_gate,
    apply_saturation_gate,
    train_calibrator_v3,
)
from .routing_v3 import (
    fit_oof_probability_calibrator,
    fixed_grid_ltt_ucb,
    shift_aware_ltt_ucb,
    shift_distance,
)
from .protocol_v3 import validate_entity_disjoint, validate_dataset_dir, freeze_predictions_then_score, freeze_prediction_batch_then_score

__all__ = [
    "encode_frozen",
    "encode_images_clip",
    "encode_videos_clip",
    "encode_modality",
    "ResidualCalibratorV2",
    "train_calibrator",
    "apply_calibrator",
    "generate_candidates",
    "build_pair_features",
    "fit_calibrated_scorer",
    "compute_ece",
    "select_dual_thresholds",
    "clopper_pearson_upper",
    "select_dual_thresholds_ucb",
    "route_candidates",
    "DeepSeekPairUDF",
    "VisionPairUDF",
    "MockPairUDF",
    "evaluate_predictions",
    "save_audit_json",
    "adaptive_false_negative_parameters",
    "adaptive_per_negative_infonce",
    "saturation_gate",
    "apply_saturation_gate",
    "train_calibrator_v3",
    "fit_oof_probability_calibrator",
    "fixed_grid_ltt_ucb",
    "shift_aware_ltt_ucb",
    "shift_distance",
    "validate_entity_disjoint",
    "validate_dataset_dir",
    "freeze_predictions_then_score",
    "freeze_prediction_batch_then_score",
]
