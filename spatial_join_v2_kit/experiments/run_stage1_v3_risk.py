"""Five-seed zero-API strict-inductive calibration and routing matrix.

Predictions for every method/alpha are JSONL-frozen and SHA-256 locked before
the only open of each dataset's test_blind.csv in a seed run.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_join_v2.calibrator_v3 import apply_saturation_gate, train_calibrator_v3
from spatial_join_v2.calibrator_v2 import generate_candidates
from spatial_join_v2.calibrator_v2 import CandidateRecord
from spatial_join_v2.embeddings import encode_frozen, encode_images_clip
from spatial_join_v2.protocol_v3 import (freeze_prediction_batch_then_score,
    freeze_full_table_predictions_then_score, validate_dataset_dir)
from spatial_join_v2.routing_v2 import build_pair_features, select_dual_thresholds
from spatial_join_v2.routing_v3 import fit_oof_probability_calibrator, fixed_grid_ltt_ucb, shift_aware_ltt_ucb
from spatial_join_v2.routing_v2 import select_dual_thresholds_ucb

SEEDS = [11, 29, 47, 83, 101]
ALPHAS = [0.01, 0.02, 0.05, 0.10, 0.15]
METHODS = ["empirical", "ucb_legacy_data_grid", "fixed_grid_ltt_ucb", "shift_aware_crc"]
DATASETS = {
    "dblp_acm_entity_disjoint": "text",
    "abt_buy_entity_disjoint": "text",
    "walmart_amazon_entity_disjoint": "text",
    "paws_join": "text",
    "pet_join": "image",
}
TOP_K = 20
FULL_TABLE_DATASETS = {"abt_buy_entity_disjoint", "walmart_amazon_entity_disjoint", "dblp_acm_entity_disjoint"}


def read_rows(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_data(name, modality):
    d = ROOT / "data" / "v3" / name
    sides = {side: read_rows(d / f"{side}.csv") for side in ("left", "right")}
    ids = {side: [r["id"] for r in sides[side]] for side in sides}
    if modality == "image":
        vectors, cache = encode_images_clip([r["payload"] for r in sides["left"]], cache_dir=ROOT / "data" / "cache_emb")
        right_vectors, cache_r = encode_images_clip([r["payload"] for r in sides["right"]], cache_dir=ROOT / "data" / "cache_emb")
    else:
        vectors, cache = encode_frozen([r["payload"] for r in sides["left"]], cache_dir=ROOT / "data" / "cache_emb")
        right_vectors, cache_r = encode_frozen([r["payload"] for r in sides["right"]], cache_dir=ROOT / "data" / "cache_emb")
    members = json.loads((d / "split_members.json").read_text(encoding="utf-8"))
    audit = validate_dataset_dir(d)
    return d, sides, ids, vectors, right_vectors, members, {"left": cache, "right": cache_r}, audit


def split_objects(split, ids, sides, left_emb, right_emb, members):
    left_ids = members[split]["left_ids"]
    right_ids = members[split]["right_ids"]
    ilook, irlook = {x: i for i, x in enumerate(ids["left"])}, {x: i for i, x in enumerate(ids["right"])}
    li, ri = [ilook[x] for x in left_ids], [irlook[x] for x in right_ids]
    local_l, local_r = {x: i for i, x in enumerate(left_ids)}, {x: i for i, x in enumerate(right_ids)}
    payload_l = [sides["left"][ilook[x]]["payload"] for x in left_ids]
    payload_r = [sides["right"][irlook[x]]["payload"] for x in right_ids]
    return left_ids, right_ids, left_emb[li], right_emb[ri], payload_l, payload_r, local_l, local_r


def read_split_pairs(d, split):
    return {(r["left_id"], r["right_id"]): int(r["label"]) for r in read_rows(d / f"{split}.csv")}


def candidate_set(data, split, raw_left, raw_right, cal_left, cal_right, active, modality, top_k=TOP_K):
    left_ids, right_ids, rl, rr, pl, pr, _, _ = data
    cands = generate_candidates(rl, rr, cal_left, cal_right, top_k=top_k, similarity_gap=2.0,
                                use_calibrated=bool(active))
    features = build_pair_features(cands, pl, pr, modality=modality,
                                   calibration_active=bool(active))
    keyed = {(left_ids[c.left_idx], right_ids[c.right_idx]): (c, features[i])
             for i, c in enumerate(cands)}
    return cands, features, keyed


def features_for_labelled_pairs(data, cal_left, cal_right, active, modality, pair_labels):
    """Create scorer features for benchmark-labelled pairs, including non-TopK pairs."""
    left_ids, right_ids, raw_left, raw_right, payload_l, payload_r, left_lookup, right_lookup = data
    raw_sim = raw_left @ raw_right.T
    cal_sim = cal_left @ cal_right.T if active else raw_sim
    row_max = np.max(cal_sim, axis=1)
    records, labels = [], []
    for (lid, rid), label in pair_labels.items():
        if lid not in left_lookup or rid not in right_lookup:
            continue
        i, j = left_lookup[lid], right_lookup[rid]
        rank = int(np.count_nonzero(cal_sim[i] > cal_sim[i, j]))
        margin = float(row_max[i] - cal_sim[i, j])
        records.append(CandidateRecord(i, j, rank, float(raw_sim[i, j]), float(cal_sim[i, j]), margin))
        labels.append(label)
    X = build_pair_features(records, payload_l, payload_r, modality=modality,
                            calibration_active=bool(active))
    return X, np.asarray(labels, dtype=np.int32)


def metrics(scored):
    tp = fp = fn = review = accepts = rejects = 0
    positives = sum(r["label"] == 1 for r in scored)
    negatives = sum(r["label"] == 0 for r in scored)
    hit = 0
    r_at = {k: 0 for k in (1, 3, 5, 10, 20)}
    for r in scored:
        y, route = r["label"], r.get("route", "candidate_miss")
        rank = r.get("rank")
        if rank is not None:
            if y == 1:
                hit += 1
                for k in r_at:
                    r_at[k] += int(rank < k)
            if route == "review":
                review += 1
        pred = 1 if route == "accept" else y if route == "review" else 0
        accepts += int(route == "accept")
        rejects += int(route == "reject")
        tp += int(pred == 1 and y == 1)
        fp += int(pred == 1 and y == 0)
        fn += int(pred == 0 and y == 1)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    return {
        "candidate_recall": hit / max(1, positives),
        "candidate_recall_at_k": {str(k): r_at[k] / max(1, positives) for k in r_at},
        "f1_mock_review_oracle": f1, "precision_mock_review_oracle": precision,
        "recall_mock_review_oracle": recall, "tp": tp, "fp": fp, "fn": fn,
        "review_rate_over_labelled_test_pairs": review / max(1, len(scored)),
        "review_rate_over_full_pair_universe": review / max(1, len(scored)),
        "accept_fpr": sum(r["label"] == 0 and r.get("route") == "accept" for r in scored) / max(1, negatives),
        "reject_fnr": sum(r["label"] == 1 and r.get("route") == "reject" for r in scored) / max(1, positives),
        "test_positive_pairs": positives, "test_negative_pairs": negatives,
        "test_pair_rows": len(scored), "auto_accepts": accepts, "auto_rejects": rejects,
    }


def run_dataset(name, modality):
    d, sides, ids, raw_l, raw_r, members, cache, split_audit = load_data(name, modality)
    result = {"dataset": name, "modality": modality,
              "protocol": {"split": ["train_fit", "train_cal", "val_select", "test_blind"],
                           "entity_disjoint": "six pairwise left/right intersections verified 0/0",
                           "negative_pool_mode": "inductive_strict",
                           "train_cal_role": "calibrator early-stop monitor only",
                           "probability_calibration": "5-fold train_fit OOF Platt",
                           "blind_scoring": "all predictions JSONL+SHA-256 before one test_blind.csv read per seed",
                           "review_evaluation": "Mock Oracle upper-bound, not real API measurement",
                           "remote_api_calls": 0,
                           "negative_sampling": "see data/v3/<dataset>/manifest.json"},
              "hyperparameters": {"hidden_dim": 64, "epochs": 30, "early_stopping_patience": 5,
                                  "top_m_neg": 24, "gamma": 0.5, "fn_temperature": "max(sigma_positive/2, 0.02)",
                                  "temperature": 0.12, "dropout": 0.3, "learning_rate": 3e-4,
                                  "weight_decay": 5e-2, "lambda_reg": 0.5,
                                  "scorer": {"type": "HistGradientBoostingClassifier", "max_depth": 5,
                                             "learning_rate": 0.05, "max_iter": 200,
                                             "l2_regularization": 1.0},
                                  "oof_calibration_folds": 5},
              "split_audit": split_audit,
              "embedding_cache_keys": cache, "top_k": TOP_K, "alphas": ALPHAS,
              "methods": METHODS, "per_seed": []}
    aggregate_rows = defaultdict(list)
    for seed in SEEDS:
        fit = split_objects("train_fit", ids, sides, raw_l, raw_r, members)
        cal = split_objects("train_cal", ids, sides, raw_l, raw_r, members)
        val = split_objects("val_select", ids, sides, raw_l, raw_r, members)
        test = split_objects("test_blind", ids, sides, raw_l, raw_r, members)
        if name in FULL_TABLE_DATASETS:
            # Test queries are the entity-disjoint blind left partition. Their
            # retrieval pool is the complete official tableB.
            test = (test[0], ids["right"], test[2], raw_r, test[4],
                    [r["payload"] for r in sides["right"]], test[6],
                    {ident: i for i, ident in enumerate(ids["right"])})
        fit_pairs_raw, cal_pairs_raw, val_pairs_raw = (read_split_pairs(d, s) for s in ("train_fit", "train_cal", "val_select"))
        fit_pos = {(fit[6][a], fit[7][b]) for (a, b), y in fit_pairs_raw.items() if y == 1}
        cal_pos = {(cal[6][a], cal[7][b]) for (a, b), y in cal_pairs_raw.items() if y == 1}
        val_pos = {(val[6][a], val[7][b]) for (a, b), y in val_pairs_raw.items() if y == 1}
        model, audit = train_calibrator_v3(
            fit[2], fit[3], fit_pos, cal[2], cal[3], cal_pos,
            hidden_dim=64, epochs=30, patience=5, top_m_neg=24, seed=seed,
            dynamic_negatives=True, adaptive_debias=True, gamma=0.5,
        )
        fit_cal_l = apply_saturation_gate(fit[2], __import__("spatial_join_v2").apply_calibrator(model, fit[2]), audit["calibration_active"])
        fit_cal_r = apply_saturation_gate(fit[3], __import__("spatial_join_v2").apply_calibrator(model, fit[3]), audit["calibration_active"])
        val_cal_l = apply_saturation_gate(val[2], __import__("spatial_join_v2").apply_calibrator(model, val[2]), audit["calibration_active"])
        val_cal_r = apply_saturation_gate(val[3], __import__("spatial_join_v2").apply_calibrator(model, val[3]), audit["calibration_active"])
        test_cal_l = apply_saturation_gate(test[2], __import__("spatial_join_v2").apply_calibrator(model, test[2]), audit["calibration_active"])
        test_cal_r = apply_saturation_gate(test[3], __import__("spatial_join_v2").apply_calibrator(model, test[3]), audit["calibration_active"])
        fit_data = fit[:2] + fit[2:4] + fit[4:6] + fit[6:8]
        val_data = val[:2] + val[2:4] + val[4:6] + val[6:8]
        test_data = test[:2] + test[2:4] + test[4:6] + test[6:8]
        X_fit, y_fit = features_for_labelled_pairs(fit_data, fit_cal_l, fit_cal_r,
                                                    audit["calibration_active"], modality, fit_pairs_raw)
        if len(np.unique(y_fit)) != 2:
            raise RuntimeError(f"{name} seed {seed} train candidate set lacks both classes")
        classifier = HistGradientBoostingClassifier(max_depth=5, learning_rate=0.05, max_iter=200,
                                                     l2_regularization=1.0, random_state=seed)
        scorer, oof_audit = fit_oof_probability_calibrator(X_fit, y_fit, classifier, "platt", 5, seed)
        X_val, y_val = features_for_labelled_pairs(val_data, val_cal_l, val_cal_r,
                                                    audit["calibration_active"], modality, val_pairs_raw)
        p_val = scorer.predict_proba(X_val)[:, 1]
        _, _, test_keyed = candidate_set(test_data, "test_blind", test[2], test[3], test_cal_l, test_cal_r, audit["calibration_active"], modality)
        all_test_keys = list(test_keyed)
        X_test = np.asarray([test_keyed[key][1] for key in all_test_keys], dtype=np.float32)
        p_test = scorer.predict_proba(X_test)[:, 1]
        variant_batches = {}
        threshold_record = {}
        for alpha in ALPHAS:
            thresholds = {
                "empirical": select_dual_thresholds(p_val, y_val, alpha, alpha),
                "ucb_legacy_data_grid": select_dual_thresholds_ucb(p_val, y_val, alpha, alpha, 0.05),
                "fixed_grid_ltt_ucb": fixed_grid_ltt_ucb(p_val, y_val, alpha, 0.05, 99),
            }
            thresholds["shift_aware_crc"], shift_audit = shift_aware_ltt_ucb(
                p_val, y_val, p_test, alpha, 0.05, eta=1.0, distance="wasserstein", grid_size=99)
            threshold_record[str(alpha)] = {
                m: {"tau_l": th[0], "tau_h": th[1],
                    "overlap_fallback": bool(th == (-1.0, 2.0))}
                for m, th in thresholds.items()}
            threshold_record[str(alpha)]["shift_aware_crc"]["shift"] = shift_audit
            for method, (lo, hi) in thresholds.items():
                route = np.full(len(p_test), "review", dtype=object)
                route[p_test <= lo] = "reject"
                route[p_test >= hi] = "accept"
                name_key = f"a{alpha:.2f}_{method}"
                path = ROOT / "results_v3" / name / f"seed_{seed}" / f"{name_key}.jsonl"
                variant_batches[str(path)] = [
                    {"left_id": key[0], "right_id": key[1], "rank": int(test_keyed[key][0].rank),
                     "probability": float(p_test[i]), "route": str(route[i]),
                     "predicted_match": bool(route[i] == "accept"), "top_k": TOP_K,
                     "calibration_active": bool(audit["calibration_active"])}
                    for i, key in enumerate(all_test_keys)
                ]
        # All variants are written and hashed before the single test labels read below.
        if name in FULL_TABLE_DATASETS:
            scored_by_file, hashes = freeze_full_table_predictions_then_score(
                variant_batches, d / "full_positive_pairs.csv", test[0], test[1], top_ks=(5, 10, 20), test_blind_csv=d / "test_blind.csv")
            for met in scored_by_file.values():
                met["candidate_recall"] = met["candidate_recall_at_k"]["20"]
                met["review_rate_over_full_pair_universe"] = met["review_rate_full_pair_universe"]
                met["review_rate_over_labelled_test_pairs"] = met["review_rate_full_pair_universe"]
        else:
            scored_by_file, hashes = freeze_prediction_batch_then_score(variant_batches, d / "test_blind.csv")
        seed_row = {"seed": seed, "calibrator_audit": audit, "oof_calibration": oof_audit,
                    "thresholds": threshold_record, "prediction_sha256": hashes, "metrics": {}}
        for path, scored in scored_by_file.items():
            key = Path(path).stem
            met = scored if name in FULL_TABLE_DATASETS else metrics(scored)
            seed_row["metrics"][key] = met
            alpha_token, method = key.split("_", 1)
            alpha = float(alpha_token[1:])
            aggregate_rows[(method, alpha)].append(met)
        result["per_seed"].append(seed_row)
        print(f"{name} seed={seed} active={audit['calibration_active']} r10={audit['train_cal_recall_best']:.4f}", flush=True)
    result["mean_sample_std"] = {}
    result["threshold_mean_sample_std_and_violations"] = {}
    for (method, alpha), rows in sorted(aggregate_rows.items()):
        fields = ["candidate_recall", "f1_mock_review_oracle", "review_rate_over_full_pair_universe", "accept_fpr", "reject_fnr"]
        result["mean_sample_std"][f"{method}_alpha_{alpha:.2f}"] = {
            metric: {"mean": float(np.mean([r[metric] for r in rows])),
                    "sample_std": float(np.std([r[metric] for r in rows], ddof=1))}
            for metric in fields
        }
        lower = [x["thresholds"][str(alpha)][method]["tau_l"] for x in result["per_seed"]]
        upper = [x["thresholds"][str(alpha)][method]["tau_h"] for x in result["per_seed"]]
        violations = sum(r["accept_fpr"] > alpha or r["reject_fnr"] > alpha for r in rows)
        review_rates = np.asarray([r["review_rate_over_labelled_test_pairs"] for r in rows], dtype=float)
        result["threshold_mean_sample_std_and_violations"][f"{method}_alpha_{alpha:.2f}"] = {
            "tau_l_mean": float(np.mean(lower)), "tau_l_sample_std": float(np.std(lower, ddof=1)),
            "tau_h_mean": float(np.mean(upper)), "tau_h_sample_std": float(np.std(upper, ddof=1)),
            "review_rate_median": float(np.median(review_rates)),
            "review_rate_iqr": float(np.quantile(review_rates, .75) - np.quantile(review_rates, .25)),
            "test_risk_violations_count_over_5": int(violations),
        }
    return result


def main():
    (ROOT / "results_v3").mkdir(exist_ok=True)
    root_summary = {"protocol": {
        "split": ["train_fit", "train_cal", "val_select", "test_blind"],
        "require_entity_disjoint": "all six split pairs 0/0 left/right intersection",
        "test_protocol": "all JSONL variants written and SHA-256 hashed before exactly one test_blind.csv read per dataset/seed",
        "calibrator": "train_fit-only strict inductive; train_cal only early-stop monitor",
        "probability_calibration": "5-fold OOF within train_fit",
        "top_k": TOP_K, "seeds": SEEDS, "alphas": ALPHAS,
        "hyperparameters": {"hidden_dim": 64, "epochs": 30, "patience": 5, "top_m_neg": 24,
                            "gamma": 0.5, "adaptive_debias": True, "temperature": 0.12,
                            "dropout": 0.3, "lr": 3e-4, "weight_decay": 5e-2,
                            "lambda_reg": 0.5, "device": "cpu",
                            "scorer": "HistGradientBoostingClassifier(depth=5, lr=0.05, max_iter=200, L2=1)",
                            "oof_calibration_folds": 5},
        "remote_api_calls": 0,
    }, "datasets": {}}
    for name, modality in DATASETS.items():
        root_summary["datasets"][name] = run_dataset(name, modality)
        path = ROOT / "results_v3" / name / "summary.json"
        path.write_text(json.dumps(root_summary["datasets"][name], indent=2), encoding="utf-8")
    (ROOT / "results_v3" / "summary.json").write_text(json.dumps(root_summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

