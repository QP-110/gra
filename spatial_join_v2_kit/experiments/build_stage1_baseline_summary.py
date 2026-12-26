"""Index completed zero-API baselines without relabelling their scope."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_v3"


def main():
    cross = json.loads((OUT / "cross_encoder" / "summary.json").read_text(encoding="utf-8"))
    routing = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    ablation_root = OUT / "calibrator_ablation"
    datasets = {}
    for name, ablation in ((d.name, json.loads((d / "summary.json").read_text(encoding="utf-8")))
                           for d in ablation_root.iterdir() if d.is_dir()):
        if name not in routing["datasets"]:
            continue
        standard = ablation["mean_sample_std"].get("standard_infonce", {})
        cascade = routing["datasets"][name]["mean_sample_std"].get("fixed_grid_ltt_ucb_alpha_0.05", {})
        datasets[name] = {
            "sc_block_supervised_contrastive_proxy": {
                "interpretation": "strict-inductive Standard InfoNCE candidate blocker; embedding-only proxy for SC-Block",
                "candidate_recall_at_k_mean_sample_std": standard,
                "per_seed_prediction_hashes": [
                    seed["test_candidate_recall_at_k"]["standard_infonce"]["prediction_sha256"]
                    for seed in ablation["per_seed"]
                ],
            },
            "single_agent_cascade": {
                "interpretation": "OOF GBDT/Platt + fixed-grid LTT-UCB + mock review oracle; zero remote calls",
                "alpha_0_05_metrics_mean_sample_std": cascade,
                "thresholds_and_violations": routing["datasets"][name]["threshold_mean_sample_std_and_violations"].get("fixed_grid_ltt_ucb_alpha_0.05"),
                "prediction_sha256": [
                    h for seed in routing["datasets"][name]["per_seed"]
                    for key, h in seed["prediction_sha256"].items()
                    if key.endswith("_fixed_grid_ltt_ucb.jsonl") and "a0.05_" in key
                ],
            },
        }
    result = {
        "protocol": {"remote_api_calls": 0,
                     "strict_inductive_negative_pool": True,
                     "entity_disjoint": "six pairwise split member intersections verified 0/0",
                     "sc_block_note": "The reported proxy is standard supervised contrastive blocking, not a reproduction of any named SC-Block paper implementation.",
                     "cascade_note": "This is a locally implemented single-agent decision cascade with a mock review oracle, not a BARGAIN or LOTUS benchmark reproduction."},
        "cross_encoder_zero_shot_and_limited_finetune": cross,
        "datasets": datasets,
    }
    (OUT / "external_baselines_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(OUT / "external_baselines_summary.json")


if __name__ == "__main__":
    main()

