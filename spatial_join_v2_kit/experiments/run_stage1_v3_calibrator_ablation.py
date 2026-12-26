"""Strict-inductive five-seed residual-calibrator ablations with frozen test outputs."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_join_v2.calibrator_v2 import apply_calibrator, generate_candidates, train_calibrator
from spatial_join_v2.calibrator_v3 import apply_saturation_gate, train_calibrator_v3
from spatial_join_v2.protocol_v3 import (freeze_prediction_batch_then_score,
                                         freeze_full_table_predictions_then_score)

from run_stage1_v3_risk import DATASETS, SEEDS, TOP_K, load_data, split_objects, read_split_pairs

CONFIGS = {
    "raw_encoder": {"train": False},
    "naive_mlp": {"train": True, "use_residual": False, "adaptive_debias": False},
    "fixed_negatives": {"train": True, "dynamic_negatives": False},
    "standard_infonce": {"train": True, "adaptive_debias": False},
    "legacy_hardcoded_fn_debiased": {"train": True, "legacy_fn_debiased": True},
    "adaptive_gamma_0.0": {"train": True, "gamma": 0.0},
    "adaptive_gamma_0.5": {"train": True, "gamma": 0.5},
    "adaptive_gamma_1.0": {"train": True, "gamma": 1.0},
    "without_anchor": {"train": True, "use_anchor": False},
    "without_early_stopping": {"train": True, "early_stopping": False},
}
DATASETS_TO_RUN = ["abt_buy_entity_disjoint", "walmart_amazon_entity_disjoint", "pet_join", "dblp_acm_entity_disjoint", "paws_join"]
FULL_TABLE_DATASETS = {"abt_buy_entity_disjoint", "walmart_amazon_entity_disjoint", "dblp_acm_entity_disjoint"}


def recall(cands, positives, left_ids, right_ids, k):
    pos = {(a, b) for a, b in positives}
    retrieved = {(left_ids[c.left_idx], right_ids[c.right_idx]) for c in cands if c.rank < k}
    return len(pos & retrieved) / max(1, len(pos))


def main():
    root = ROOT / "results_v3" / "calibrator_ablation"
    root.mkdir(parents=True, exist_ok=True)
    for name in DATASETS_TO_RUN:
        modality = DATASETS[name]
        d, sides, ids, raw_l, raw_r, members, cache, split_audit = load_data(name, modality)
        ds_root = root / name
        records = []
        grouped = {conf: {str(k): [] for k in (1, 3, 5, 10, 20)} for conf in CONFIGS}
        for seed in SEEDS:
            fit = split_objects("train_fit", ids, sides, raw_l, raw_r, members)
            cal = split_objects("train_cal", ids, sides, raw_l, raw_r, members)
            val = split_objects("val_select", ids, sides, raw_l, raw_r, members)
            test = split_objects("test_blind", ids, sides, raw_l, raw_r, members)
            if name in FULL_TABLE_DATASETS:
                test = (test[0], ids["right"], test[2], raw_r, test[4],
                        [r["payload"] for r in sides["right"]], test[6],
                        {ident: i for i, ident in enumerate(ids["right"])})
            fit_rows, cal_rows, val_rows = (read_split_pairs(d, split) for split in ("train_fit", "train_cal", "val_select"))
            fit_pos = {(fit[6][a], fit[7][b]) for (a, b), y in fit_rows.items() if y == 1}
            cal_pos = {(cal[6][a], cal[7][b]) for (a, b), y in cal_rows.items() if y == 1}
            val_pos = {(val[6][a], val[7][b]) for (a, b), y in val_rows.items() if y == 1}
            bundles = {}
            audits = {}
            val_scores = {}
            test_batches = {}
            for config_name, config in CONFIGS.items():
                active = False
                if config.get("train"):
                    options = {k: v for k, v in config.items() if k != "train"}
                    if options.pop("legacy_fn_debiased", False):
                        model, audit = train_calibrator(
                            fit[2], fit[3], fit_pos, hidden_dim=64, top_m_neg=24,
                            epochs=30, batch_size=128, lr=3e-4, weight_decay=5e-2,
                            temperature=0.12, lambda_reg=0.5, dropout=0.3,
                            monitor_emb_left=cal[2], monitor_emb_right=cal[3],
                            monitor_pos_pairs=cal_pos, monitor_top_k=10,
                            early_stopping_patience=5, dynamic_negatives=True,
                            early_stopping=True, fn_debiased=True, seed=seed,
                            negative_pool_left=fit[2], negative_pool_right=fit[3],
                            negative_pool_pos_pairs=fit_pos, inductive_negative_pool=True,
                        )
                    else:
                        model, audit = train_calibrator_v3(
                            fit[2], fit[3], fit_pos, cal[2], cal[3], cal_pos,
                            hidden_dim=64, epochs=30, patience=5, top_m_neg=24, seed=seed,
                            **options,
                        )
                    cal_left = apply_calibrator(model, cal[2])
                    cal_right = apply_calibrator(model, cal[3])
                    raw_r10 = recall(generate_candidates(cal[2], cal[3], cal[2], cal[3], 10, 2.0, False),
                                     {(cal[0][i], cal[1][j]) for i, j in cal_pos}, cal[0], cal[1], 10)
                    cal_r10 = recall(generate_candidates(cal[2], cal[3], cal_left, cal_right, 10, 2.0, True),
                                     {(cal[0][i], cal[1][j]) for i, j in cal_pos}, cal[0], cal[1], 10)
                    audit["calibration_active"] = bool(audit["best_epoch"] != 0 and cal_r10 - raw_r10 >= 0.002)
                    active = audit["calibration_active"]
                    audits[config_name] = audit
                else:
                    model = None
                    audits[config_name] = {"calibration_active": False, "best_epoch": 0,
                                           "negative_pool_mode": "inductive_strict", "epochs_run": 0,
                                           "raw_encoder_only": True}
                cal_fit_l = apply_saturation_gate(fit[2], apply_calibrator(model, fit[2]) if model else fit[2], active)
                cal_fit_r = apply_saturation_gate(fit[3], apply_calibrator(model, fit[3]) if model else fit[3], active)
                cal_val_l = apply_saturation_gate(val[2], apply_calibrator(model, val[2]) if model else val[2], active)
                cal_val_r = apply_saturation_gate(val[3], apply_calibrator(model, val[3]) if model else val[3], active)
                cal_test_l = apply_saturation_gate(test[2], apply_calibrator(model, test[2]) if model else test[2], active)
                cal_test_r = apply_saturation_gate(test[3], apply_calibrator(model, test[3]) if model else test[3], active)
                val_cands = generate_candidates(val[2], val[3], cal_val_l, cal_val_r, TOP_K, 2.0, active)
                test_cands = generate_candidates(test[2], test[3], cal_test_l, cal_test_r, TOP_K, 2.0, active)
                val_ids = {(val[0][i], val[1][j]) for i, j in val_pos}
                val_scores[config_name] = {str(k): recall(val_cands, val_ids, val[0], val[1], k) for k in (1, 3, 5, 10, 20)}
                out = ds_root / f"seed_{seed}" / f"{config_name}.jsonl"
                test_batches[str(out)] = [
                    {"left_id": test[0][c.left_idx], "right_id": test[1][c.right_idx],
                     "rank": int(c.rank), "top_k": TOP_K, "calibration_active": bool(active)}
                    for c in test_cands
                ]
            if name in FULL_TABLE_DATASETS:
                scored, hashes = freeze_full_table_predictions_then_score(
                    test_batches, d / "full_positive_pairs.csv", test[0], test[1], top_ks=(1, 3, 5, 10, 20), test_blind_csv=d / "test_blind.csv")
            else:
                scored, hashes = freeze_prediction_batch_then_score(test_batches, d / "test_blind.csv")
            per_config_test = {}
            for config_name, config in CONFIGS.items():
                file_path = str(ds_root / f"seed_{seed}" / f"{config_name}.jsonl")
                if name in FULL_TABLE_DATASETS:
                    test_r = scored[file_path]["candidate_recall_at_k"]
                else:
                    rows = scored[file_path]
                    positives = [x for x in rows if x["label"] == 1]
                    test_r = {str(k): sum(x.get("rank") is not None and x["rank"] < k for x in positives) / max(1, len(positives)) for k in (1, 3, 5, 10, 20)}
                per_config_test[config_name] = {"candidate_recall_at_k": test_r,
                                                "prediction_sha256": hashes[file_path],
                                                "prediction_jsonl": file_path,
                                                "calibration_active": audits[config_name]["calibration_active"]}
                for k, value in test_r.items():
                    grouped[config_name][k].append(value)
            records.append({"seed": seed, "calibrator_audit": audits, "val_candidate_recall_at_k": val_scores,
                            "test_candidate_recall_at_k": per_config_test})
            print(f"ablation {name} seed={seed}", flush=True)
        summary = {"dataset": name, "protocol": {
            "split": ["train_fit", "train_cal", "val_select", "test_blind"],
            "entity_disjoint": "all six left/right intersections 0/0", "negative_pool_mode": "inductive_strict",
            "test_blind": "all configurations frozen and SHA-256 hashed before one test_blind.csv read per seed",
            "top_k": TOP_K, "seeds": SEEDS, "remote_api_calls": 0,
            "shared_hyperparameters": {"hidden_dim": 64, "epochs": 30, "patience": 5,
                                        "top_m_neg": 24, "temperature": 0.12, "dropout": 0.3,
                                        "learning_rate": 3e-4, "weight_decay": 5e-2,
                                        "lambda_reg": 0.5},
            "configurations": CONFIGS,
            "excluded_by_strict_inductive_policy": ["transductive_pool"],
        }, "split_audit": split_audit, "embedding_cache_keys": cache, "per_seed": records,
        "mean_sample_std": {conf: {k: {"mean": float(np.mean(values)),
                                             "sample_std": float(np.std(values, ddof=1))}
                                          for k, values in grouped[conf].items()}
                             for conf in CONFIGS}}
        (ds_root / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("calibrator ablation matrix complete")


if __name__ == "__main__":
    main()

