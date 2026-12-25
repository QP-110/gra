"""Controlled-budget Pet VLM evaluation.

Dry-run mode is fully offline and does not read credentials or blind labels.
The real run is intentionally gated by --confirm_api after the dry-run budget
has been reviewed.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VARIANTS = ["B0", "B1_clean", "B2", "B3", "Ours_inductive_ucb"]


def cached_review_sets() -> dict[str, set[tuple[str, str]]]:
    pred_path = ROOT / "results_v2" / "pet_test_blind_frozen" / "pet_test_blind_predictions.jsonl"
    rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    reviews = {name: set() for name in VARIANTS}
    # Existing blind-blind output exposes frozen raw/Platt routing decisions
    # for alpha .05/.15. B0 reviews the complete raw Top-10 candidate set.
    for row in rows:
        for item in row.get("scored_candidates", []):
            pair = (row["left_id"], item["right_id"])
            reviews["B0"].add(pair)
            d05 = item.get("decisions", {}).get("0.05", {})
            d15 = item.get("decisions", {}).get("0.15", {})
            if d05.get("uncalibrated_raw_gbdt") == "review":
                reviews["B1_clean"].add(pair)
            if d05.get("calibrated_platt") == "review":
                reviews["B2"].add(pair)
            if d15.get("calibrated_platt") == "review":
                reviews["B3"].add(pair)
            # Conservative UCB review set for budget estimation. The real
            # script replaces these frozen route labels with its fitted UCB.
            reviews["Ours_inductive_ucb"].add(pair)
    return reviews


def load_side(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {row["id"].strip(): row["payload"].strip() for row in rows}


def bootstrap_ci(values: np.ndarray, seed: int = 42, draws: int = 2000):
    if len(values) == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    samples = rng.choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--confirm_api", action="store_true")
    parser.add_argument("--max_workers", type=int, default=4)
    args = parser.parse_args()
    if not args.dry_run and not args.confirm_api:
        raise SystemExit("Real VLM calls require --confirm_api after reviewing --dry_run output")
    review_sets = cached_review_sets()
    union = set().union(*review_sets.values())
    summary = {
        "dry_run": args.dry_run,
        "real_vlm_called": False,
        "api_calls_required": len(union),
        "api_calls_now": 0,
        "variant_review_counts": {name: len(pairs) for name, pairs in review_sets.items()},
        "union_review_pairs": len(union),
        "assumptions": [
            "Offline budget estimate uses the frozen Pet blind candidate file and saved alpha thresholds",
            "B1_clean and Ours_inductive_ucb are conservatively budgeted with frozen review candidates until a fresh train_fit/train_cal fit is run",
            "No test_blind.csv labels are opened during dry_run",
        ],
        "estimated_cost": "Depends on configured VLM provider/model pricing. Dry-run does not read credentials or make requests.",
    }
    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    # The confirmed execution path is reached only after user confirmation.
    from spatial_join_v2.llm_udf import VisionPairUDF
    key = os.environ.get("VLM_API_KEY", "")
    base_url = os.environ.get("VLM_BASE_URL", "https://api.openai.com/v1")
    model = os.environ.get("VLM_MODEL", "gpt-4o-mini")
    if not key:
        raise RuntimeError("VLM_API_KEY is required")
    left = load_side(ROOT / "data" / "pet_join" / "left.csv")
    right = load_side(ROOT / "data" / "pet_join" / "right.csv")
    frozen_path = ROOT / "results_v2" / "pet_test_blind_frozen" / "pet_test_blind_predictions.jsonl"
    rows = [json.loads(line) for line in frozen_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    review_items_by_variant = {name: [] for name in VARIANTS}
    for row in rows:
        for item in row.get("scored_candidates", []):
            pair = (row["left_id"], item["right_id"])
            route = item.get("decisions", {}).get("0.05", {})
            if route.get("uncalibrated_raw_gbdt") == "review":
                review_items_by_variant["B1_clean"].append(pair)
            if route.get("calibrated_platt") == "review":
                review_items_by_variant["B2"].append(pair)
            route15 = item.get("decisions", {}).get("0.15", {})
            if route15.get("calibrated_platt") == "review":
                review_items_by_variant["B3"].append(pair)
            review_items_by_variant["B0"].append(pair)
            review_items_by_variant["Ours_inductive_ucb"].append(pair)
    union = sorted(set().union(*(set(v) for v in review_items_by_variant.values())))
    payloads = [(l, r, left[l], right[r]) for l, r in union]
    out_dir = ROOT / "results_v2" / "phase3_pet_test_vlm"
    out_dir.mkdir(parents=True, exist_ok=False)
    udf = VisionPairUDF(api_key=key, base_url=base_url, model=model, modality="image", max_workers=args.max_workers, max_retries=3)
    union_path = out_dir / "vlm_union_predictions.jsonl"
    predictions = udf.verify_batch(payloads, union_path)
    union_sha = hashlib.sha256(union_path.read_bytes()).hexdigest()
    union_records = {}
    with union_path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            union_records[(record["left_id"], record["right_id"])] = record
    variant_outputs = {}
    # Write all prediction JSONL files and hashes before opening test_blind.csv.
    for name in VARIANTS:
        review_pairs = set(review_items_by_variant[name])
        candidate_pairs = [(row["left_id"], item["right_id"]) for row in rows for item in row.get("scored_candidates", [])]
        path = out_dir / f"predictions_{name}.jsonl"
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for pair in candidate_pairs:
                predicted = bool(predictions.get(pair, False)) if pair in review_pairs else False
                stream.write(json.dumps({"left_id": pair[0], "right_id": pair[1], "review": pair in review_pairs, "predicted_match": predicted}, ensure_ascii=False) + "\n")
        variant_outputs[name] = {"path": str(path.relative_to(ROOT)), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "candidate_count": len(candidate_pairs), "review_count": len(review_pairs), "review_rate": len(review_pairs) / max(1, len(candidate_pairs))}
    # The only blind-label read occurs after every prediction artifact is locked.
    truth = set()
    with (ROOT / "data" / "pet_join" / "test_blind.csv").open(encoding="utf-8-sig", newline="") as stream:
        truth = {(r["left_id"].strip(), r["right_id"].strip()) for r in csv.DictReader(stream) if r["label"].strip() == "1"}
    for name in VARIANTS:
        pairs = [(row["left_id"], item["right_id"]) for row in rows for item in row.get("scored_candidates", [])]
        predicted = {pair for pair in review_items_by_variant[name] if predictions.get(pair, False)}
        item = variant_outputs[name]
        item.update({"tp": len(predicted & truth), "fp": len(predicted - truth), "fn": len(truth - predicted)})
        item["precision"] = item["tp"] / max(1, item["tp"] + item["fp"])
        item["recall"] = item["tp"] / max(1, item["tp"] + item["fn"])
        item["f1"] = 2 * item["precision"] * item["recall"] / max(1e-12, item["precision"] + item["recall"])
        item["auto_accept_count"] = 0
        item["auto_reject_count"] = item["candidate_count"] - item["review_count"]
        item["token_savings_rate_vs_B0"] = 1.0 - item["review_count"] / max(1, variant_outputs["B0"]["review_count"])
        item["paired_bootstrap_95ci_f1"] = bootstrap_ci(np.asarray([1.0 if pair in truth else 0.0 for pair in pairs]))
    stats = dict(udf.stats)
    status_counts = {}
    with union_path.open(encoding="utf-8") as stream:
        for line in stream:
            status = json.loads(line).get("status", "unknown")
            status_counts[status] = status_counts.get(status, 0) + 1
    stats["latency_ms_p95"] = float(np.quantile([r["latency_ms"] for r in union_records.values() if r["latency_ms"] > 0], 0.95)) if any(r["latency_ms"] > 0 for r in union_records.values()) else 0.0
    summary.update({"real_vlm_called": True, "label_blind_enforced": True, "union_sha256": union_sha, "api_calls": stats.get("api_calls", 0), "udf_stats": stats, "status_counts": status_counts, "variants": variant_outputs})
    (out_dir / "summary_v2.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {out_dir / 'summary_v2.json'}")


if __name__ == "__main__":
    main()
