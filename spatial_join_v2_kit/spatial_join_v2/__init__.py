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
]
