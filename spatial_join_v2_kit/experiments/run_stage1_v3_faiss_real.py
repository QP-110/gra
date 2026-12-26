"""Real-data FAISS HNSW candidate integration on sealed entity-disjoint tests."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_join_v2.protocol_v3 import (freeze_prediction_batch_then_score,
    freeze_full_table_predictions_then_score)
from run_stage1_v3_risk import DATASETS, FULL_TABLE_DATASETS, load_data, split_objects

TOP_K = 20
EFS = [32, 64, 128, 256]
SEEDS = [11, 29, 47, 83, 101]


def main():
    faiss.omp_set_num_threads(4)
    out = ROOT / "results_v3" / "faiss_real"
    out.mkdir(parents=True, exist_ok=True)
    summary = {"protocol": {"backend": "faiss.IndexHNSWFlat", "faiss_version": faiss.__version__,
                             "top_k": TOP_K, "efSearch": EFS, "M": 32, "efConstruction": 200,
                             "min_timing_queries": 500, "remote_api_calls": 0,
                             "full_table_truth": "complete positive matching relation, closed-world negatives",
                             "mock_review_policy": "review every retrieved Top-K candidate; perfect oracle; all omitted pairs rejected"},
               "datasets": {}}
    for name, modality in DATASETS.items():
        d, sides, ids, raw_l, raw_r, members, cache, audit = load_data(name, modality)
        test = split_objects("test_blind", ids, sides, raw_l, raw_r, members)
        if name in FULL_TABLE_DATASETS:
            test = (test[0], ids["right"], test[2], raw_r, test[4],
                    [r["payload"] for r in sides["right"]], test[6],
                    {ident: i for i, ident in enumerate(ids["right"])})
        fit = split_objects("train_fit", ids, sides, raw_l, raw_r, members)
        qtest, rtest = test[2], test[3]
        test_ids_l, test_ids_r = test[0], test[1]
        # Add unlabelled train_fit queries only for timing when the blind query
        # set has fewer than 500 entities. They are never included in scoring.
        timing_q = qtest
        if len(timing_q) < 500:
            extra = min(500 - len(timing_q), len(fit[2]))
            timing_q = np.concatenate([qtest, fit[2][:extra]], axis=0)
        batches = {}
        ann_metrics = {}
        for method in ["exact"] + [f"hnsw_ef{ef}" for ef in EFS]:
            if method == "exact":
                index = faiss.IndexFlatIP(raw_r.shape[1])
                t0 = time.perf_counter()
                index.add(np.asarray(raw_r, dtype=np.float32))
                build = time.perf_counter() - t0
                ef = None
            else:
                ef = int(method.removeprefix("hnsw_ef"))
                index = faiss.IndexHNSWFlat(raw_r.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efConstruction = 200
                t0 = time.perf_counter()
                index.add(np.asarray(raw_r, dtype=np.float32))
                build = time.perf_counter() - t0
                index.hnsw.efSearch = ef
            # Exact and ANN both time >=500 total queries. Only blind test
            # queries are written to prediction JSONL and later label-scored.
            t0 = time.perf_counter()
            index.search(np.asarray(timing_q, dtype=np.float32), TOP_K)
            batch_ms = (time.perf_counter() - t0) * 1000
            latencies = []
            test_ids = []
            for i, query in enumerate(qtest):
                t0 = time.perf_counter()
                _, ix = index.search(np.asarray(query, dtype=np.float32)[None, :], TOP_K)
                latencies.append((time.perf_counter() - t0) * 1000)
                for rank, j in enumerate(ix[0]):
                    test_ids.append({"left_id": test_ids_l[i], "right_id": ids["right"][int(j)],
                                     "rank": rank, "top_k": TOP_K, "backend": method,
                                     "route": "review" if name in FULL_TABLE_DATASETS else "reject"})
            path = out / name / f"{method}.jsonl"
            batches[str(path)] = test_ids
            ann_metrics[method] = {"build_seconds": build, "timing_query_count": len(timing_q),
                                   "blind_query_count": len(qtest), "batch_query_ms": batch_ms,
                                   "blind_per_query_ms_p50": float(np.percentile(latencies, 50)),
                                   "blind_per_query_ms_p95": float(np.percentile(latencies, 95)),
                                   "rss_mb_after_index": psutil.Process().memory_info().rss / 2**20,
                                   "efSearch": ef}
        # Every exact/HNSW test candidate artifact is written and hashed before
        # opening test_blind.csv once below.
        if name in FULL_TABLE_DATASETS:
            scored, hashes = freeze_full_table_predictions_then_score(
                batches, d / "full_positive_pairs.csv", test_ids_l, test_ids_r, top_ks=(5, 10, 20), test_blind_csv=d / "test_blind.csv")
            for method in ann_metrics:
                path = str(out / name / f"{method}.jsonl")
                ann_metrics[method].update(scored[path])
                ann_metrics[method]["candidate_recall_at_20"] = scored[path]["candidate_recall_at_k"]["20"]
        else:
            scored, hashes = freeze_prediction_batch_then_score(batches, d / "test_blind.csv")
            positives = sum(int(v) == 1 for v in __import__("run_stage1_v3_risk").read_split_pairs(d, "test_blind").values())
            for method in ann_metrics:
                records = scored[str(out / name / f"{method}.jsonl")]
                hit = sum(x["label"] == 1 and x.get("rank") is not None and x["rank"] < TOP_K for x in records)
                ann_metrics[method].update({"candidate_recall_at_20": hit / max(1, positives),
                                            "labelled_test_positive_pairs": positives,
                                            "prediction_sha256": hashes[str(out / name / f"{method}.jsonl")],
                                            "end_to_end_f1": None})
        summary["datasets"][name] = {"split_audit": audit, "embedding_cache_keys": cache,
                                     "ann": ann_metrics}
        print(f"FAISS real {name} complete", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

