"""Freeze and audit Oxford-IIIT Pet test_blind without any UDF/API calls.

The first phase reads only left/right.csv, train_fit.csv, train_cal.csv,
val_select.csv, and split_members.json. It writes and hashes all unlabeled
test predictions before the second phase opens test_blind.csv exactly once.
No oracle labels are used to create predictions and no F1 is reported.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spatial_join_v2 import (  # noqa: E402
    apply_calibrator,
    build_pair_features,
    compute_ece,
    encode_modality,
    fit_calibrated_scorer,
    generate_candidates,
    route_candidates,
    select_dual_thresholds,
    train_calibrator,
)
from spatial_join_v2.calibrator_v2 import CandidateRecord  # noqa: E402


ALPHAS = [0.05, 0.15]
TOP_KS = [1, 3, 5, 10, 20]


def load_side(path: Path) -> tuple[list[str], list[str]]:
    ids, payloads = [], []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            ids.append(row["id"].strip())
            payloads.append(row["payload"].strip())
    return ids, payloads


def load_pos(path: Path) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["label"].strip() == "1":
                pairs.add((row["left_id"].strip(), row["right_id"].strip()))
    return pairs


def write_jsonl(path: Path, records: list[dict]) -> str:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("data/pet_join"))
    parser.add_argument("--out_dir", type=Path, default=Path("results_v2/pet_test_blind_frozen"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    members = json.loads((args.data_dir / "split_members.json").read_text(encoding="utf-8"))
    ids_a, items_a = load_side(args.data_dir / "left.csv")
    ids_b, items_b = load_side(args.data_dir / "right.csv")
    id2idx_a = {value: idx for idx, value in enumerate(ids_a)}
    id2idx_b = {value: idx for idx, value in enumerate(ids_b)}

    # Phase 1: all labels used here are from train_fit/train_cal/val_select only.
    fit_pos = load_pos(args.data_dir / "train_fit.csv")
    cal_pos = load_pos(args.data_dir / "train_cal.csv")
    val_pos = load_pos(args.data_dir / "val_select.csv")
    fit_pos_idx = {(id2idx_a[left], id2idx_b[right]) for left, right in fit_pos}

    raw_a, hash_a = encode_modality("image", items_a, model_name="openai/clip-vit-base-patch32")
    raw_b, hash_b = encode_modality("image", items_b, model_name="openai/clip-vit-base-patch32")

    cal_left_global = [id2idx_a[value] for value in members["train_cal"]["left_ids"]]
    cal_right_global = [id2idx_b[value] for value in members["train_cal"]["right_ids"]]
    cal_left_lookup = {global_idx: local_idx for local_idx, global_idx in enumerate(cal_left_global)}
    cal_right_lookup = {global_idx: local_idx for local_idx, global_idx in enumerate(cal_right_global)}
    cal_pos_idx = {
        (cal_left_lookup[id2idx_a[left]], cal_right_lookup[id2idx_b[right]])
        for left, right in cal_pos
        if id2idx_a[left] in cal_left_lookup and id2idx_b[right] in cal_right_lookup
    }
    cal_model, calibrator_audit = train_calibrator(
        raw_a,
        raw_b,
        fit_pos_idx,
        monitor_emb_left=raw_a[cal_left_global],
        monitor_emb_right=raw_b[cal_right_global],
        monitor_pos_pairs=cal_pos_idx,
        seed=args.seed,
    )
    cal_a = apply_calibrator(cal_model, raw_a)
    cal_b = apply_calibrator(cal_model, raw_b)

    def sub_candidates(split_name: str, top_k: int, use_calibrated: bool) -> list[CandidateRecord]:
        left_indices = [id2idx_a[value] for value in members[split_name]["left_ids"]]
        right_indices = [id2idx_b[value] for value in members[split_name]["right_ids"]]
        local = generate_candidates(
            raw_a[left_indices],
            raw_b[right_indices],
            cal_a[left_indices],
            cal_b[right_indices],
            top_k=top_k,
            similarity_gap=1.2,
            use_calibrated=use_calibrated,
        )
        return [
            CandidateRecord(
                left_idx=left_indices[item.left_idx],
                right_idx=right_indices[item.right_idx],
                rank=item.rank,
                raw_cos=item.raw_cos,
                cal_cos=item.cal_cos,
                cal_margin_to_top1=item.cal_margin_to_top1,
            )
            for item in local
        ]

    def split_dataset(split_name: str, positives: set[tuple[str, str]]):
        candidates = sub_candidates(split_name, 10, True)
        features = build_pair_features(candidates, items_a, items_b, modality="image")
        labels = np.array(
            [(ids_a[item.left_idx], ids_b[item.right_idx]) in positives for item in candidates],
            dtype=np.int32,
        )
        return candidates, features, labels

    _, x_fit_cal, y_fit_cal = split_dataset("train_fit", fit_pos)
    _, x_cal_cal, y_cal_cal = split_dataset("train_cal", cal_pos)
    val_candidates_cal, x_val_cal, y_val = split_dataset("val_select", val_pos)
    base_cal, platt_cal = fit_calibrated_scorer(x_fit_cal, y_fit_cal, x_cal_cal, y_cal_cal, seed=args.seed)
    val_raw_probs = base_cal.predict_proba(x_val_cal)[:, 1]
    val_platt_probs = platt_cal.predict_proba(x_val_cal)[:, 1]

    thresholds = {}
    for alpha in ALPHAS:
        raw_l, raw_h = select_dual_thresholds(val_raw_probs, y_val, alpha, alpha)
        platt_l, platt_h = select_dual_thresholds(val_platt_probs, y_val, alpha, alpha)
        thresholds[str(alpha)] = {
            "uncalibrated_raw_gbdt": {"tau_l": raw_l, "tau_h": raw_h},
            "calibrated_platt": {"tau_l": platt_l, "tau_h": platt_h},
        }

    test_members = members["test_blind"]
    test_left_global = [id2idx_a[value] for value in test_members["left_ids"]]
    test_right_global = [id2idx_b[value] for value in test_members["right_ids"]]
    test_left_by_idx = {idx: value for idx, value in zip(test_left_global, test_members["left_ids"])}
    test_right_by_idx = {idx: value for idx, value in zip(test_right_global, test_members["right_ids"])}

    raw_candidates_by_k = {
        k: sub_candidates("test_blind", k, False) for k in TOP_KS
    }
    cal_candidates_by_k = {
        k: sub_candidates("test_blind", k, True) for k in TOP_KS
    }
    test_cal_candidates = cal_candidates_by_k[10]
    x_test_cal = build_pair_features(test_cal_candidates, items_a, items_b, modality="image")
    test_raw_probs = base_cal.predict_proba(x_test_cal)[:, 1]
    test_platt_probs = platt_cal.predict_proba(x_test_cal)[:, 1]
    test_cal_pairs = [(ids_a[item.left_idx], ids_b[item.right_idx]) for item in test_cal_candidates]

    def serialise_candidates(candidates: list[CandidateRecord]) -> dict[str, list[dict]]:
        by_left: dict[str, list[dict]] = {}
        for item in candidates:
            left_id = ids_a[item.left_idx]
            by_left.setdefault(left_id, []).append({
                "right_id": ids_b[item.right_idx],
                "rank": item.rank,
                "raw_cos": round(item.raw_cos, 6),
                "cal_cos": round(item.cal_cos, 6),
            })
        return by_left

    raw_serialised = {str(k): serialise_candidates(raw_candidates_by_k[k]) for k in TOP_KS}
    cal_serialised = {str(k): serialise_candidates(cal_candidates_by_k[k]) for k in TOP_KS}
    score_records_by_left: dict[str, dict] = {}
    for item, raw_prob, platt_prob in zip(test_cal_candidates, test_raw_probs, test_platt_probs):
        left_id = ids_a[item.left_idx]
        score_records_by_left.setdefault(left_id, {"left_id": left_id, "scored_candidates": []})[
            "scored_candidates"
        ].append({
            "right_id": ids_b[item.right_idx],
            "rank": item.rank,
            "raw_gbdt_probability": round(float(raw_prob), 8),
            "platt_probability": round(float(platt_prob), 8),
            "decisions": {
                str(alpha): {
                    "uncalibrated_raw_gbdt": route_candidates(
                        np.array([raw_prob]),
                        thresholds[str(alpha)]["uncalibrated_raw_gbdt"]["tau_l"],
                        thresholds[str(alpha)]["uncalibrated_raw_gbdt"]["tau_h"],
                    )[0],
                    "calibrated_platt": route_candidates(
                        np.array([platt_prob]),
                        thresholds[str(alpha)]["calibrated_platt"]["tau_l"],
                        thresholds[str(alpha)]["calibrated_platt"]["tau_h"],
                    )[0],
                }
                for alpha in ALPHAS
            },
        })

    prediction_records = []
    for left_id in test_members["left_ids"]:
        prediction_records.append({
            "left_id": left_id,
            "raw_topk_candidates": {str(k): raw_serialised[str(k)].get(left_id, []) for k in TOP_KS},
            "calibrated_topk_candidates": {str(k): cal_serialised[str(k)].get(left_id, []) for k in TOP_KS},
            "scored_candidates": score_records_by_left.get(left_id, {}).get("scored_candidates", []),
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.out_dir / "pet_test_blind_predictions.jsonl"
    prediction_sha256 = write_jsonl(predictions_path, prediction_records)
    decisions_summary = {
        "protocol": {
            "eval_split": "test_blind",
            "prediction_labels_included": False,
            "udf_mode": "none",
            "real_vlm_called": False,
            "test_blind_csv_read": False,
        },
        "thresholds_frozen_on": "val_select",
        "thresholds": thresholds,
        "prediction_sha256": prediction_sha256,
        "prediction_records": len(prediction_records),
        "scored_candidate_count": len(test_cal_candidates),
    }
    decisions_path = args.out_dir / "decisions_summary_blind.json"
    decisions_path.write_text(json.dumps(decisions_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    decisions_sha256 = hashlib.sha256(decisions_path.read_bytes()).hexdigest()
    print(f"[FROZEN] Wrote unlabeled predictions and SHA-256: {prediction_sha256}")
    print(f"[FROZEN] Wrote decisions summary and SHA-256: {decisions_sha256}")

    # Phase 2: this is the sole opening of test_blind.csv, after prediction hashing.
    test_pos = load_pos(args.data_dir / "test_blind.csv")

    topk_recall = {"raw": {}, "calibrated": {}, "delta_calibrated_minus_raw": {}}
    for k in TOP_KS:
        raw_pairs = {
            (ids_a[item.left_idx], ids_b[item.right_idx]) for item in raw_candidates_by_k[k]
        }
        cal_pairs = {
            (ids_a[item.left_idx], ids_b[item.right_idx]) for item in cal_candidates_by_k[k]
        }
        raw_recall = len(raw_pairs & test_pos) / max(1, len(test_pos))
        cal_recall = len(cal_pairs & test_pos) / max(1, len(test_pos))
        topk_recall["raw"][str(k)] = round(raw_recall, 4)
        topk_recall["calibrated"][str(k)] = round(cal_recall, 4)
        topk_recall["delta_calibrated_minus_raw"][str(k)] = round(cal_recall - raw_recall, 4)

    test_labels = np.array([1 if pair in test_pos else 0 for pair in test_cal_pairs], dtype=np.int32)
    ece_raw, bins_raw = compute_ece(test_raw_probs, test_labels)
    ece_platt, bins_platt = compute_ece(test_platt_probs, test_labels)

    def split_statistics(probabilities: np.ndarray, alpha: float, route_name: str) -> dict:
        tau_l = thresholds[str(alpha)][route_name]["tau_l"]
        tau_h = thresholds[str(alpha)][route_name]["tau_h"]
        decisions = route_candidates(probabilities, tau_l, tau_h)
        accepted = decisions == "accept"
        rejected = decisions == "reject"
        reviewed = decisions == "review"
        auto_accept_fp = int(((accepted) & (test_labels == 0)).sum())
        auto_reject_fn = int(((rejected) & (test_labels == 1)).sum())
        accept_count = int(accepted.sum())
        reject_count = int(rejected.sum())
        total_pos = max(1, int(test_labels.sum()))
        return {
            "tau_l": tau_l,
            "tau_h": tau_h,
            "candidate_count": len(test_labels),
            "review_count": int(reviewed.sum()),
            "review_rate": round(float(reviewed.mean()), 4),
            "auto_accept": accept_count,
            "auto_reject": reject_count,
            "auto_accept_fp": auto_accept_fp,
            "auto_reject_fn": auto_reject_fn,
            "auto_accept_fp_rate_among_accepts": round(auto_accept_fp / max(1, accept_count), 4),
            "auto_reject_fn_rate_among_positives": round(auto_reject_fn / total_pos, 4),
        }

    routing = {
        str(alpha): {
            "uncalibrated_raw_gbdt": split_statistics(test_raw_probs, alpha, "uncalibrated_raw_gbdt"),
            "calibrated_platt": split_statistics(test_platt_probs, alpha, "calibrated_platt"),
        }
        for alpha in ALPHAS
    }

    summary = {
        "protocol": {
            "modality": "image",
            "encoder_model": "openai/clip-vit-base-patch32",
            "eval_split": "test_blind",
            "udf_mode": "none",
            "real_vlm_called": False,
            "strict_prediction_hash_before_label_read": True,
            "test_blind_csv_open_count": 1,
            "prediction_sha256": prediction_sha256,
            "decisions_summary_sha256": decisions_sha256,
            "emb_hash_left": hash_a,
            "emb_hash_right": hash_b,
        },
        "calibrator_audit": calibrator_audit,
        "topk_candidate_recall": topk_recall,
        "calibration_diagnostics": {
            "uncalibrated_raw_gbdt_ece": ece_raw,
            "calibrated_platt_ece": ece_platt,
            "bins_uncalibrated_raw_gbdt": bins_raw,
            "bins_calibrated_platt": bins_platt,
        },
        "routing": routing,
    }
    summary_path = args.out_dir / "summary_pet_test_blind.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    recall_ks = np.array(TOP_KS)
    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=220)
    ax.plot(recall_ks, [topk_recall["raw"][str(k)] for k in TOP_KS], "o-", lw=2, label="Raw CLIP", color="#c0392b")
    ax.plot(recall_ks, [topk_recall["calibrated"][str(k)] for k in TOP_KS], "s-", lw=2, label="Residual calibrated", color="#2471a3")
    ax.set_xlabel("Top-k candidate budget")
    ax.set_ylabel("Candidate recall on test_blind")
    ax.set_title("Pet Test-Blind Top-k Candidate Recall")
    ax.set_xticks(TOP_KS)
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(args.out_dir / "fig_pet_test_topk_recall.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.8, 4.4), dpi=220)
    ax.plot([0, 1], [0, 1], "--", color="#666666", lw=1.2, label="Perfect calibration")
    if bins_raw:
        ax.plot([item["avg_conf"] for item in bins_raw], [item["avg_acc"] for item in bins_raw], "o-", label=f"Raw GBDT (ECE={ece_raw:.4f})", color="#d35400")
    if bins_platt:
        ax.plot([item["avg_conf"] for item in bins_platt], [item["avg_acc"] for item in bins_platt], "s-", label=f"Platt (ECE={ece_platt:.4f})", color="#1e8449")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Empirical positive fraction")
    ax.set_title("Pet Test-Blind Calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(args.out_dir / "fig_pet_test_calibration.png", dpi=220)
    plt.close(fig)

    print(f"[OK] Saved {summary_path}")
    print(f"[OK] Prediction SHA-256: {prediction_sha256}")
    print(f"[OK] test_blind labels opened exactly once, after prediction hashing")


if __name__ == "__main__":
    main()
