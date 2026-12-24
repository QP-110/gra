from __future__ import annotations
import json
from pathlib import Path


def evaluate_predictions(
    cand_pairs: list[tuple[str, str]],
    decisions: list[str],
    pred_pairs: set[tuple[str, str]],
    truth_pairs: set[tuple[str, str]],
) -> dict:
    """
    四层联合审计指标：
    1. 候选层: candidate_count, candidate_recall
    2. 决策层: auto_accept, auto_reject, review_count 及各自占比与自动区错误率
    3. 质量层: TP, FP, FN, Precision, Recall, F1
    """
    cand_set = set(cand_pairs)
    cand_truth = cand_set & truth_pairs
    cand_recall = len(cand_truth) / max(1, len(truth_pairs))

    tp = len(pred_pairs & truth_pairs)
    fp = len(pred_pairs - truth_pairs)
    fn = len(truth_pairs - pred_pairs)
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)

    n_c = max(1, len(cand_pairs))
    auto_accept_pairs = [p for p, d in zip(cand_pairs, decisions) if d == "accept"]
    auto_reject_pairs = [p for p, d in zip(cand_pairs, decisions) if d == "reject"]
    review_pairs = [p for p, d in zip(cand_pairs, decisions) if d == "review"]

    auto_fp = sum(1 for p in auto_accept_pairs if p not in truth_pairs)
    auto_fn = sum(1 for p in auto_reject_pairs if p in truth_pairs)

    return {
        "candidate_count": len(cand_pairs),
        "candidate_truth_hits": len(cand_truth),
        "candidate_recall": round(cand_recall, 4),
        "auto_accept_count": len(auto_accept_pairs),
        "auto_reject_count": len(auto_reject_pairs),
        "review_count": len(review_pairs),
        "auto_coverage_rate": round((len(auto_accept_pairs) + len(auto_reject_pairs)) / n_c, 4),
        "review_rate": round(len(review_pairs) / n_c, 4),
        "auto_accept_fp": auto_fp,
        "auto_reject_fn": auto_fn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def save_audit_json(payload: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
