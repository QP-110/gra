"""Zero-API empirical versus exact-UCB risk-controlled routing audit."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_join_v2 import select_dual_thresholds, select_dual_thresholds_ucb  # noqa: E402

ALPHAS = [0.01, 0.02, 0.05, 0.10, 0.15]
DELTAS = [0.10, 0.05, 0.01]
DATASETS = {
    "pet": ("pet_join", "image_be05f62ef5db3849", "image_75f098aba1adccd4", "pet_test_blind_frozen"),
    "dblp_acm": ("dblp_acm_join", "text_7a78ff903ad88670", "text_25f9b95d4e2c16de", "dblp_acm_test_deepseek"),
    "paws": ("paws_join", "text_5c329bf4a0d2beae", "text_f03cb5d390814d59", "paws_test_deepseek"),
}


def load_side(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [r["id"].strip() for r in csv.DictReader(stream)]


def load_pos(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return {(r["left_id"].strip(), r["right_id"].strip()) for r in csv.DictReader(stream) if r["label"].strip() == "1"}


def raw_split_rows(data_dir, emb_a, emb_b, ids_a, ids_b, split, top_k=5):
    members = json.loads((data_dir / "split_members.json").read_text(encoding="utf-8"))[split]
    id2a, id2b = {v: i for i, v in enumerate(ids_a)}, {v: i for i, v in enumerate(ids_b)}
    left, right = [id2a[x] for x in members["left_ids"]], [id2b[x] for x in members["right_ids"]]
    sim = emb_a[left] @ emb_b[right].T
    rows = []
    for i, left_idx in enumerate(left):
        for rank, j in enumerate(np.argsort(-sim[i], kind="mergesort")[:top_k]):
            rows.append((ids_a[left_idx], ids_b[right[int(j)]], float((sim[i, int(j)] + 1.0) / 2.0), rank))
    return rows


def frozen_rows(result_dir: Path, name: str):
    path = result_dir / "predictions_B1_raw_calibrated_route.jsonl"
    rows = []
    if name == "pet":
        for line in (result_dir / "pet_test_blind_predictions.jsonl").open(encoding="utf-8"):
            record = json.loads(line)
            for item in record.get("scored_candidates", []):
                # Recompute the same raw-cosine proxy used for validation below
                # so train/test probabilities share one scale.
                rows.append((record["left_id"], item["right_id"], None, int(item["rank"])))
        return rows
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            # Frozen files contain routes but no probability. The raw cached
            # cosine proxy is supplied by the caller for reproducible scoring.
            rows.append((record["left_id"], record["right_id"], None, 0))
    return rows


def evaluate(rows, tau_l, tau_h, truth, union_cache):
    accepted = [r for r in rows if r[2] >= tau_h]
    rejected = [r for r in rows if r[2] <= tau_l]
    reviews = [r for r in rows if tau_l < r[2] < tau_h]
    auto_accept_fp = sum((r[0], r[1]) not in truth for r in accepted)
    auto_reject_fn = sum((r[0], r[1]) in truth for r in rejected)
    pred = {(r[0], r[1]) for r in accepted}
    pred.update((r[0], r[1]) for r in reviews if union_cache.get((r[0], r[1]), False))
    return {
        "candidate_count": len(rows),
        "auto_accept_count": len(accepted),
        "auto_reject_count": len(rejected),
        "review_count": len(reviews),
        "review_rate": len(reviews) / max(1, len(rows)),
        "actual_auto_accept_fp_rate": auto_accept_fp / max(1, len(accepted)),
        "actual_auto_reject_fn_rate": auto_reject_fn / max(1, len(truth)),
        "auto_accept_fp": auto_accept_fp,
        "auto_reject_fn": auto_reject_fn,
        "predicted_pairs_after_review": len(pred),
    }


def run_dataset(name, spec):
    data_dir = ROOT / "data" / spec[0]
    result_dir = ROOT / "results_v2" / spec[3]
    ids_a, ids_b = load_side(data_dir / "left.csv"), load_side(data_dir / "right.csv")
    emb_a = np.load(ROOT / "data" / "cache_emb" / f"{spec[1]}.npy")
    emb_b = np.load(ROOT / "data" / "cache_emb" / f"{spec[2]}.npy")
    val_truth = load_pos(data_dir / "val_select.csv")
    test_truth = load_pos(data_dir / "test_blind.csv")
    val_rows = raw_split_rows(data_dir, emb_a, emb_b, ids_a, ids_b, "val_select")
    test = frozen_rows(result_dir, name)
    if any(row[2] is None for row in test):
        index_a, index_b = {v: i for i, v in enumerate(ids_a)}, {v: i for i, v in enumerate(ids_b)}
        for idx, row in enumerate(test):
            test[idx] = (row[0], row[1], float((emb_a[index_a[row[0]]] @ emb_b[index_b[row[1]]] + 1.0) / 2.0), row[3])
    val_y = np.asarray([(r[0], r[1]) in val_truth for r in val_rows], dtype=np.int32)
    val_p = np.asarray([r[2] for r in val_rows], dtype=float)
    union_cache = {}
    union_path = result_dir / "deepseek_union_predictions.jsonl"
    if union_path.exists():
        with union_path.open(encoding="utf-8") as stream:
            for line in stream:
                r = json.loads(line)
                union_cache[(r["left_id"], r["right_id"])] = bool(r["pred"])
    output = {}
    for alpha in ALPHAS:
        empirical_tau = select_dual_thresholds(val_p, val_y, alpha, alpha)
        empirical = evaluate(test, *empirical_tau, test_truth, union_cache)
        empirical["tau_l"], empirical["tau_h"] = empirical_tau
        empirical["risk_violation"] = bool(empirical["actual_auto_accept_fp_rate"] > alpha or empirical["actual_auto_reject_fn_rate"] > alpha)
        output.setdefault(str(alpha), {})["empirical"] = empirical
        for delta in DELTAS:
            tau = select_dual_thresholds_ucb(val_p, val_y, alpha, alpha, delta)
            result = evaluate(test, *tau, test_truth, union_cache)
            result["tau_l"], result["tau_h"], result["delta"] = tau[0], tau[1], delta
            result["risk_violation"] = bool(result["actual_auto_accept_fp_rate"] > alpha or result["actual_auto_reject_fn_rate"] > alpha)
            output[str(alpha)][f"ucb_delta_{delta}"] = result
    return {"protocol": {"dataset": name, "api_calls": 0, "union_cache_pairs": len(union_cache)}, "grid": output}


def main():
    summary = {"protocol": {"alphas": ALPHAS, "deltas": DELTAS, "api_calls": 0, "risk_definition": "actual test auto-error rates"}, "datasets": {name: run_dataset(name, spec) for name, spec in DATASETS.items()}}
    out_dir = ROOT / "results_v2" / "phase2_ucb_routing"
    out_dir.mkdir(parents=True, exist_ok=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, data in summary["datasets"].items():
        print(f"{name}: evaluated empirical and {len(DELTAS)} UCB deltas across {len(ALPHAS)} alphas")
    print(f"[OK] wrote {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
