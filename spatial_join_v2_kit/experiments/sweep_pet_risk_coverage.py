"""Offline risk/coverage sweep for Oxford-IIIT Pet val_select.

This script intentionally reads only left/right.csv, train_fit.csv, train_cal.csv,
val_select.csv, and split_members.json. It never opens test_blind.csv and never
constructs a UDF.
"""
from __future__ import annotations

import argparse
import csv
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
    encode_modality,
    evaluate_predictions,
    fit_calibrated_scorer,
    generate_candidates,
    route_candidates,
    select_dual_thresholds,
    train_calibrator,
)
from spatial_join_v2.calibrator_v2 import CandidateRecord  # noqa: E402


ALPHAS = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25]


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("data/pet_join"))
    parser.add_argument("--out_dir", type=Path, default=Path("results_v2/pet_val_mock_v2"))
    parser.add_argument("--top_k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    members = json.loads((args.data_dir / "split_members.json").read_text(encoding="utf-8"))
    ids_a, items_a = load_side(args.data_dir / "left.csv")
    ids_b, items_b = load_side(args.data_dir / "right.csv")
    id2idx_a = {value: idx for idx, value in enumerate(ids_a)}
    id2idx_b = {value: idx for idx, value in enumerate(ids_b)}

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

    def split_dataset(split_name: str, positives: set[tuple[str, str]], use_calibrated: bool):
        candidates = sub_candidates(split_name, args.top_k, use_calibrated)
        features = build_pair_features(candidates, items_a, items_b, modality="image")
        labels = np.array(
            [(ids_a[item.left_idx], ids_b[item.right_idx]) in positives for item in candidates],
            dtype=np.int32,
        )
        return candidates, features, labels

    _, x_fit_cal, y_fit_cal = split_dataset("train_fit", fit_pos, True)
    _, x_cal_cal, y_cal_cal = split_dataset("train_cal", cal_pos, True)
    val_candidates_cal, x_val_cal, y_val = split_dataset("val_select", val_pos, True)
    _, x_fit_raw, y_fit_raw = split_dataset("train_fit", fit_pos, False)
    _, x_cal_raw, y_cal_raw = split_dataset("train_cal", cal_pos, False)

    base_cal, platt_cal = fit_calibrated_scorer(x_fit_cal, y_fit_cal, x_cal_cal, y_cal_cal, seed=args.seed)
    fit_calibrated_scorer(x_fit_raw, y_fit_raw, x_cal_raw, y_cal_raw, seed=args.seed)
    raw_gbdt_probs = base_cal.predict_proba(x_val_cal)[:, 1]
    platt_probs = platt_cal.predict_proba(x_val_cal)[:, 1]
    candidate_pairs = [(ids_a[item.left_idx], ids_b[item.right_idx]) for item in val_candidates_cal]

    def evaluate_curve(probs: np.ndarray, alpha: float) -> dict:
        tau_l, tau_h = select_dual_thresholds(probs, y_val, alpha, alpha)
        decisions = route_candidates(probs, tau_l, tau_h)
        auto_accept = {
            pair for pair, decision in zip(candidate_pairs, decisions) if decision == "accept"
        }
        reviewed_truth = {
            pair
            for pair, decision in zip(candidate_pairs, decisions)
            if decision == "review" and pair in val_pos
        }
        metrics = evaluate_predictions(
            candidate_pairs,
            decisions,
            auto_accept | reviewed_truth,
            val_pos,
        )
        return {
            "tau_l": tau_l,
            "tau_h": tau_h,
            "review_rate": metrics["review_rate"],
            "auto_accept": metrics["auto_accept_count"],
            "auto_reject": metrics["auto_reject_count"],
            "f1": metrics["f1"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
        }

    rows = []
    for alpha in ALPHAS:
        rows.append({
            "top_k": args.top_k,
            "alpha": alpha,
            "calibrated_platt": evaluate_curve(platt_probs, alpha),
            "uncalibrated_raw_gbdt": evaluate_curve(raw_gbdt_probs, alpha),
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.out_dir / "risk_coverage_sweep.json"
    output_path.write_text(
        json.dumps(
            {
                "protocol": {
                    "modality": "image",
                    "data_dir": str(args.data_dir),
                    "eval_split": "val_select",
                    "top_k": args.top_k,
                    "risk_alphas": ALPHAS,
                    "encoder_model": "openai/clip-vit-base-patch32",
                    "emb_hash_left": hash_a,
                    "emb_hash_right": hash_b,
                    "oracle_review": True,
                    "udf_mode": "offline_oracle",
                    "test_blind_read": False,
                },
                "calibrator_audit": calibrator_audit,
                "results": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    figure_path = args.out_dir / "figures" / "fig_pet_risk_coverage.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.6, 4.4), dpi=220)
    for key, label, color, marker in (
        ("calibrated_platt", "Calibrated (Platt)", "#2471a3", "o"),
        ("uncalibrated_raw_gbdt", "Uncalibrated (Raw GBDT)", "#d35400", "s"),
    ):
        x_values = [row[key]["review_rate"] for row in rows]
        y_values = [row[key]["f1"] for row in rows]
        ax.plot(x_values, y_values, marker=marker, lw=2.0, label=label, color=color)
    ax.set_xlabel("ReviewRate on val_select")
    ax.set_ylabel("Oracle end-to-end F1")
    ax.set_title("Pet Risk–Coverage Trade-off at Top-k=10")
    ax.set_xlim(0.0, 1.05)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower left", frameon=True)
    fig.tight_layout()
    fig.savefig(figure_path, dpi=220)
    plt.close(fig)
    print(f"[OK] Saved {output_path}")
    print(f"[OK] Saved {figure_path}")


if __name__ == "__main__":
    main()
