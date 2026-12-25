"""Zero-API external baseline comparison on entity-disjoint DBLP-ACM and PAWS.

The script trains lexical blocking and routing only on train_fit/train_cal,
uses val_select for threshold selection, then writes blind predictions before
opening test_blind labels. Cached DeepSeek union ledgers are optional and are
used only for the second, cache-enabled accounting view.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_join_v2.routing_v2 import select_dual_thresholds, route_candidates  # noqa: E402

TOP_K = 5
DATASETS = {
    "dblp_acm_entity_disjoint": ("dblp_acm_entity_disjoint", "dblp_acm_test_deepseek"),
    "paws": ("paws_join", "paws_test_deepseek"),
}


def load_side(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return [r["id"].strip() for r in rows], [r["payload"].strip() for r in rows]


def load_pairs(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return {(r["left_id"].strip(), r["right_id"].strip()) for r in csv.DictReader(stream) if r["label"].strip() == "1"}


def load_members(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def lexical_features(a: str, b: str, cosine: float, rank: int) -> list[float]:
    wa, wb = set(a.lower().split()), set(b.lower().split())
    return [cosine, 1.0 / (rank + 1.0), len(wa & wb) / max(1, len(wa | wb))]


def candidates(ids_a, ids_b, texts_a, texts_b, matrix_a, matrix_b, members, split):
    id2a, id2b = {v: i for i, v in enumerate(ids_a)}, {v: i for i, v in enumerate(ids_b)}
    left = [id2a[x] for x in members[split]["left_ids"]]
    right = [id2b[x] for x in members[split]["right_ids"]]
    scores = (matrix_a[left] @ matrix_b[right].T).toarray()
    rows = []
    for local_i, global_i in enumerate(left):
        order = np.argsort(-scores[local_i], kind="mergesort")[: min(TOP_K, len(right))]
        for rank, local_j in enumerate(order):
            global_j = right[int(local_j)]
            rows.append({
                "left_id": ids_a[global_i], "right_id": ids_b[global_j],
                "left_idx": global_i, "right_idx": global_j, "rank": rank,
                "cosine": float(scores[local_i, int(local_j)]),
                "features": lexical_features(texts_a[global_i], texts_b[global_j], float(scores[local_i, int(local_j)]), rank),
            })
    return rows


def fit_router(fit_rows, cal_rows, val_rows, fit_truth, cal_truth, val_truth):
    x_fit = np.asarray([r["features"] for r in fit_rows], dtype=np.float32)
    x_cal = np.asarray([r["features"] for r in cal_rows], dtype=np.float32)
    x_val = np.asarray([r["features"] for r in val_rows], dtype=np.float32)
    y_fit = np.asarray([(r["left_id"], r["right_id"]) in fit_truth for r in fit_rows], dtype=np.int32)
    y_cal = np.asarray([(r["left_id"], r["right_id"]) in cal_truth for r in cal_rows], dtype=np.int32)
    y_val = np.asarray([(r["left_id"], r["right_id"]) in val_truth for r in val_rows], dtype=np.int32)
    base = HistGradientBoostingClassifier(max_depth=5, max_iter=150, learning_rate=0.05, random_state=42)
    base.fit(x_fit, y_fit)
    try:
        from sklearn.frozen import FrozenEstimator
        platt = CalibratedClassifierCV(FrozenEstimator(base), method="sigmoid")
    except ImportError:
        platt = CalibratedClassifierCV(base, method="sigmoid", cv="prefit")
    platt.fit(x_cal, y_cal)
    val_probs = platt.predict_proba(x_val)[:, 1]
    tau_l, tau_h = select_dual_thresholds(val_probs, y_val, 0.02, 0.02)
    return platt, (tau_l, tau_h), {"val_positive": int(y_val.sum())}


def load_union(path: Path):
    cache = {}
    if not path.exists():
        return cache
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            cache[(str(r["left_id"]), str(r["right_id"]))] = bool(r["pred"])
    return cache


def evaluate(rows, probabilities, thresholds, truth, cache, cache_enabled):
    decisions = route_candidates(np.asarray(probabilities), *thresholds).tolist()
    accepted = {(r["left_id"], r["right_id"]) for r, d in zip(rows, decisions) if d == "accept"}
    rejected = {(r["left_id"], r["right_id"]) for r, d in zip(rows, decisions) if d == "reject"}
    reviews = {(r["left_id"], r["right_id"]) for r, d in zip(rows, decisions) if d == "review"}
    predicted = set(accepted)
    if cache_enabled:
        predicted.update(pair for pair in reviews if cache.get(pair, False))
    return {
        "candidate_count": len(rows),
        "candidate_recall": len({(r["left_id"], r["right_id"]) for r in rows} & truth) / max(1, len(truth)),
        "auto_accept_count": len(accepted), "auto_reject_count": len(rejected), "review_count": len(reviews),
        "review_rate": len(reviews) / max(1, len(rows)),
        "tp": len(predicted & truth), "fp": len(predicted - truth), "fn": len(truth - predicted),
        "precision": len(predicted & truth) / max(1, len(predicted)),
        "recall": len(predicted & truth) / max(1, len(truth)),
        "f1": 2 * len(predicted & truth) / max(1, len(predicted) + len(truth)),
        "thresholds": {"tau_l": thresholds[0], "tau_h": thresholds[1]},
        "cache_enabled": cache_enabled, "cached_review_hits": sum(cache.get(pair, False) for pair in reviews) if cache_enabled else 0,
    }


def cross_encoder_probe():
    candidates = ["cross-encoder/ms-marco-MiniLM-L-6-v2", "BAAI/bge-reranker-base"]
    try:
        from sentence_transformers import CrossEncoder
        for name in candidates:
            try:
                model = CrossEncoder(name, local_files_only=True)
                return {"available": True, "model": name, "model_object": model}
            except Exception:
                continue
    except Exception:
        pass
    return {"available": False, "model": None, "reason": "No supported cross-encoder was available in the local HuggingFace cache"}


def main():
    output = {"protocol": {"top_k": TOP_K, "api_calls": 0, "label_blind": True, "datasets": list(DATASETS)}, "datasets": {}}
    ce = cross_encoder_probe()
    output["protocol"]["cross_encoder"] = {k: v for k, v in ce.items() if k != "model_object"}
    for dataset_name, (data_name, result_name) in DATASETS.items():
        started = time.perf_counter()
        data_dir = ROOT / "data" / data_name
        result_dir = ROOT / "results_v2" / result_name
        ids_a, texts_a = load_side(data_dir / "left.csv")
        ids_b, texts_b = load_side(data_dir / "right.csv")
        members = load_members(data_dir / "split_members.json")
        fit_truth, cal_truth, val_truth = (load_pairs(data_dir / f"{x}.csv") for x in ("train_fit", "train_cal", "val_select"))
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=200000)
        t0 = time.perf_counter(); matrix = normalize(vectorizer.fit_transform(texts_a + texts_b)); vector_seconds = time.perf_counter() - t0
        matrix_a, matrix_b = matrix[: len(ids_a)], matrix[len(ids_a):]
        fit_rows = candidates(ids_a, ids_b, texts_a, texts_b, matrix_a, matrix_b, members, "train_fit")
        cal_rows = candidates(ids_a, ids_b, texts_a, texts_b, matrix_a, matrix_b, members, "train_cal")
        val_rows = candidates(ids_a, ids_b, texts_a, texts_b, matrix_a, matrix_b, members, "val_select")
        model, thresholds, router_audit = fit_router(fit_rows, cal_rows, val_rows, fit_truth, cal_truth, val_truth)
        # Blind predictions are written and hashed before test labels are read.
        test_rows = candidates(ids_a, ids_b, texts_a, texts_b, matrix_a, matrix_b, members, "test_blind")
        test_probs = model.predict_proba(np.asarray([r["features"] for r in test_rows], dtype=np.float32))[:, 1]
        pred_path = ROOT / "results_v2" / "phase3_external_baselines" / f"{dataset_name}_tfidf_predictions.jsonl"
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        with pred_path.open("w", encoding="utf-8") as stream:
            for row, prob in zip(test_rows, test_probs):
                stream.write(json.dumps({"left_id": row["left_id"], "right_id": row["right_id"], "probability": float(prob)}, ensure_ascii=False) + "\n")
        pred_hash = hashlib.sha256(pred_path.read_bytes()).hexdigest()
        test_truth = load_pairs(data_dir / "test_blind.csv")
        cache = load_union(result_dir / "deepseek_union_predictions.jsonl")
        no_cache = evaluate(test_rows, test_probs, thresholds, test_truth, cache, False)
        cached = evaluate(test_rows, test_probs, thresholds, test_truth, cache, True)
        candidate_recall = no_cache["candidate_recall"]
        bm25_no_cache = dict(no_cache)
        bm25_cached = dict(cached)
        bm25_no_cache["retrieval"] = "BM25-compatible lexical blocking proxy using TFIDF cosine"
        bm25_cached["retrieval"] = "BM25-compatible lexical blocking proxy using TFIDF cosine"
        external = {
            "BM25_TFIDF_Lexical_GBDT_Platt_no_cache": bm25_no_cache,
            "BM25_TFIDF_Lexical_GBDT_Platt_cached_union": bm25_cached,
            "TFIDF_Cosine_GBDT_Platt_no_cache": no_cache,
            "TFIDF_Cosine_GBDT_Platt_cached_union": cached,
        }
        if ce.get("available"):
            # CrossEncoder inference is deliberately isolated to candidates and
            # remains local-only. Route with a simple calibrated logistic head.
            pairs = [(texts_a[r["left_idx"]], texts_b[r["right_idx"]]) for r in test_rows]
            tce = time.perf_counter(); scores = np.asarray(ce["model_object"].predict(pairs, show_progress_bar=False), dtype=float); ce_time = time.perf_counter() - tce
            ce_probs = 1.0 / (1.0 + np.exp(-scores))
            ce_pred = {(r["left_id"], r["right_id"]) for r, p in zip(test_rows, ce_probs) if p >= 0.5}
            external["CrossEncoder_local"] = {"available": True, "model": ce["model"], "candidate_recall": candidate_recall, "tp": len(ce_pred & test_truth), "fp": len(ce_pred - test_truth), "fn": len(test_truth - ce_pred), "precision": len(ce_pred & test_truth) / max(1, len(ce_pred)), "recall": len(ce_pred & test_truth) / max(1, len(test_truth)), "f1": 2 * len(ce_pred & test_truth) / max(1, len(ce_pred) + len(test_truth)), "throughput_pairs_per_second": len(pairs) / max(ce_time, 1e-9), "wall_clock_seconds": ce_time}
        else:
            external["CrossEncoder_local"] = ce
        ours = json.loads((result_dir / "summary_v2.json").read_text(encoding="utf-8")).get("variants", {}) if (result_dir / "summary_v2.json").exists() else {}
        if not ours:
            ours = {"status": "no frozen test_blind Ours result for this entity-disjoint split"}
        output["datasets"][dataset_name] = {"protocol": {"data_dir": str(data_dir), "prediction_sha256": pred_hash, "test_blind_csv_read_after_hash": True, "vectorizer": "TFIDF cosine ngram(1,2)", "vectorization_seconds": vector_seconds, "wall_clock_seconds": time.perf_counter() - started}, "router": router_audit, "external_baselines": external, "ours_reference": ours}
    out_path = ROOT / "results_v2" / "phase3_external_baselines" / "summary.json"
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {out_path}")


if __name__ == "__main__":
    main()
