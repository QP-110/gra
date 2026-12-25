"""Offline audit for the decontaminated raw B1 route.

The script only reads local data, embedding caches, frozen B1 predictions, and
the frozen DeepSeek union ledgers.  It never constructs an API client.  The
recomputed route uses raw embeddings for candidate generation and the raw-only
feature layout for the GBDT/Platt scorer.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spatial_join_v2.calibrator_v2 import CandidateRecord, generate_candidates
from spatial_join_v2.metrics import evaluate_predictions
from spatial_join_v2.routing_v2 import (
    build_pair_features,
    fit_calibrated_scorer,
    route_candidates,
    select_dual_thresholds,
)


DATASETS = {
    "dblp_acm": {
        "data_dir": ROOT / "data" / "dblp_acm_join",
        "result_dir": ROOT / "results_v2" / "dblp_acm_test_deepseek",
        "left_hash": "7a78ff903ad88670",
        "right_hash": "25f9b95d4e2c16de",
    },
    "paws": {
        "data_dir": ROOT / "data" / "paws_join",
        "result_dir": ROOT / "results_v2" / "paws_test_deepseek",
        "left_hash": "5c329bf4a0d2beae",
        "right_hash": "f03cb5d390814d59",
    },
}
TOP_K = 5
SIMILARITY_GAP = 1.2
RISK_ALPHA = 0.02


def load_side(path: Path) -> tuple[list[str], list[str]]:
    ids, payloads = [], []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            ids.append(row["id"].strip())
            payloads.append(row["payload"].strip())
    return ids, payloads


def load_pairs(path: Path) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if str(row["label"]).strip() == "1":
                pairs.add((row["left_id"].strip(), row["right_id"].strip()))
    return pairs


def load_members(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_union_cache(path: Path) -> dict[tuple[str, str], bool]:
    cache: dict[tuple[str, str], bool] = {}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            cache[(str(record["left_id"]), str(record["right_id"]))] = bool(record["pred"])
    return cache


def load_frozen_b1(path: Path) -> tuple[list[tuple[str, str]], list[str], set[tuple[str, str]]]:
    pairs, decisions, predicted = [], [], set()
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            pair = (str(record["left_id"]), str(record["right_id"]))
            pairs.append(pair)
            decisions.append(str(record["route"]))
            if record.get("predicted_match"):
                predicted.add(pair)
    return pairs, decisions, predicted


def raw_candidates(
    left_indices: list[int],
    right_indices: list[int],
    emb_left: np.ndarray,
    emb_right: np.ndarray,
    top_k: int = TOP_K,
) -> list[CandidateRecord]:
    local = generate_candidates(
        emb_left[left_indices],
        emb_right[right_indices],
        emb_left[left_indices],
        emb_right[right_indices],
        top_k=top_k,
        similarity_gap=SIMILARITY_GAP,
        use_calibrated=False,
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


def make_split_dataset(
    split_name: str,
    members: dict,
    ids_a: list[str],
    ids_b: list[str],
    items_a: list[str],
    items_b: list[str],
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    truth: set[tuple[str, str]],
) -> tuple[list[CandidateRecord], np.ndarray, np.ndarray]:
    id2a = {value: idx for idx, value in enumerate(ids_a)}
    id2b = {value: idx for idx, value in enumerate(ids_b)}
    left = [id2a[value] for value in members[split_name]["left_ids"]]
    right = [id2b[value] for value in members[split_name]["right_ids"]]
    candidates = raw_candidates(left, right, emb_a, emb_b)
    features = build_pair_features(
        candidates,
        items_a,
        items_b,
        modality="text",
        use_calibrated_features=False,
    )
    labels = np.asarray(
        [(ids_a[item.left_idx], ids_b[item.right_idx]) in truth for item in candidates],
        dtype=np.int32,
    )
    return candidates, features, labels


def run_dataset(name: str, config: dict) -> dict:
    data_dir = config["data_dir"]
    result_dir = config["result_dir"]
    ids_a, items_a = load_side(data_dir / "left.csv")
    ids_b, items_b = load_side(data_dir / "right.csv")
    members = load_members(data_dir / "split_members.json")
    fit_truth = load_pairs(data_dir / "train_fit.csv")
    cal_truth = load_pairs(data_dir / "train_cal.csv")
    val_truth = load_pairs(data_dir / "val_select.csv")
    test_truth = load_pairs(data_dir / "test_blind.csv")

    emb_a = np.load(ROOT / "data" / "cache_emb" / f"text_{config['left_hash']}.npy")
    emb_b = np.load(ROOT / "data" / "cache_emb" / f"text_{config['right_hash']}.npy")
    fit_cands, x_fit, y_fit = make_split_dataset(
        "train_fit", members, ids_a, ids_b, items_a, items_b, emb_a, emb_b, fit_truth
    )
    cal_cands, x_cal, y_cal = make_split_dataset(
        "train_cal", members, ids_a, ids_b, items_a, items_b, emb_a, emb_b, cal_truth
    )
    val_cands, x_val, y_val = make_split_dataset(
        "val_select", members, ids_a, ids_b, items_a, items_b, emb_a, emb_b, val_truth
    )
    test_cands, x_test, _ = make_split_dataset(
        "test_blind", members, ids_a, ids_b, items_a, items_b, emb_a, emb_b, set()
    )
    _, scorer = fit_calibrated_scorer(x_fit, y_fit, x_cal, y_cal, seed=42)
    val_probs = scorer.predict_proba(x_val)[:, 1]
    tau_l, tau_h = select_dual_thresholds(val_probs, y_val, RISK_ALPHA, RISK_ALPHA)
    test_probs = scorer.predict_proba(x_test)[:, 1]
    decisions = list(route_candidates(test_probs, tau_l, tau_h))
    candidate_pairs = [(ids_a[item.left_idx], ids_b[item.right_idx]) for item in test_cands]

    union_cache = load_union_cache(result_dir / "deepseek_union_predictions.jsonl")
    review_pairs = {pair for pair, decision in zip(candidate_pairs, decisions) if decision == "review"}
    missing_reviews = sorted(review_pairs - union_cache.keys())
    pred_after = {
        pair for pair, decision in zip(candidate_pairs, decisions) if decision == "accept"
    }
    pred_after.update(pair for pair in review_pairs if union_cache.get(pair, False))
    before_pairs, before_decisions, pred_before = load_frozen_b1(
        result_dir / "predictions_B1_raw_calibrated_route.jsonl"
    )

    before_metrics = evaluate_predictions(before_pairs, before_decisions, pred_before, test_truth)
    after_metrics = evaluate_predictions(candidate_pairs, decisions, pred_after, test_truth)
    before_metrics["source"] = "frozen_predictions_B1_raw_calibrated_route.jsonl"
    after_metrics["source"] = "recomputed_raw_only_features_with_frozen_union_cache"

    return {
        "protocol": {
            "top_k": TOP_K,
            "similarity_gap": SIMILARITY_GAP,
            "risk_alpha": RISK_ALPHA,
            "embeddings": {
                "left_sha256": hashlib.sha256(emb_a.tobytes()).hexdigest(),
                "right_sha256": hashlib.sha256(emb_b.tobytes()).hexdigest(),
            },
        },
        "before_frozen_b1": before_metrics,
        "after_clean_b1": after_metrics,
        "candidate_coverage": {
            "before": before_metrics["candidate_recall"],
            "after": after_metrics["candidate_recall"],
            "delta": round(after_metrics["candidate_recall"] - before_metrics["candidate_recall"], 4),
        },
        "review_cache": {
            "new_b1_review_pairs": len(review_pairs),
            "union_cache_pairs": len(union_cache),
            "cache_hits": len(review_pairs) - len(missing_reviews),
            "missing_pairs": len(missing_reviews),
            "missing_pair_examples": missing_reviews[:20],
            "all_new_reviews_cached": not missing_reviews,
        },
        "metric_delta": {
            key: round(after_metrics[key] - before_metrics[key], 4)
            for key in ("precision", "recall", "f1", "candidate_recall")
        },
    }


def main() -> None:
    summary = {"offline": True, "external_api_calls": 0, "datasets": {}}
    for name, config in DATASETS.items():
        summary["datasets"][name] = run_dataset(name, config)
        dataset = summary["datasets"][name]
        cache = dataset["review_cache"]
        before = dataset["before_frozen_b1"]
        after = dataset["after_clean_b1"]
        label = "PAWS" if name == "paws" else name.upper()
        print(
            f"{name}: candidate recall {before['candidate_recall']:.4f} -> "
            f"{after['candidate_recall']:.4f}, F1 {before['f1']:.4f} -> {after['f1']:.4f}, "
            f"precision {before['precision']:.4f} -> {after['precision']:.4f}, "
            f"recall {before['recall']:.4f} -> {after['recall']:.4f}"
        )
        print(
            f"  {label} new B1 review pairs in union cache: "
            f"{cache['cache_hits']}/{cache['new_b1_review_pairs']} "
            f"hit union cache, missing {cache['missing_pairs']}"
        )
    out_path = ROOT / "results_v2" / "clean_b1_audit" / "summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {out_path}")


if __name__ == "__main__":
    main()
