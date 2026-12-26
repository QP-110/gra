"""FAISS IndexHNSWFlat benchmark with 500-query scaling and sealed real labels."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_join_v2.protocol_v3 import sha256_file

SIZES = [10_000, 100_000, 500_000, 1_000_000]
EFS = [32, 64, 128, 256]
K = 20
Q = 500


def norm(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def gen(rng, centers, n, sigma=.05, chunk=20_000):
    dim = centers.shape[1]
    path = ROOT / "results_v3" / "faiss" / f"tmp_{n}_{dim}.dat"
    path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(path, mode="w+", dtype=np.float32, shape=(n, dim))
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        ids = rng.integers(0, len(centers), size=end-start)
        noise = rng.standard_normal((end-start, dim), dtype=np.float32)
        mm[start:end] = norm(centers[ids] + sigma * noise)
    mm.flush()
    return mm, path


def run_index(name, base, query, true_pairs=None, test_csv=None, save_dir=None):
    faiss.omp_set_num_threads(4)
    dim = base.shape[1]
    exact = faiss.IndexFlatIP(dim)
    exact.add(np.asarray(base, dtype=np.float32))
    t0 = time.perf_counter()
    exact_scores, exact_ids = exact.search(np.asarray(query, dtype=np.float32), K)
    exact_s = time.perf_counter() - t0
    out = {"name": name, "N": len(base), "dimension": dim, "query_count": len(query),
           "top_k": K, "exact_search_seconds": exact_s, "efSearch": {}}
    process = psutil.Process(os.getpid())
    index = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200
    before = process.memory_info().rss
    t_build = time.perf_counter()
    index.add(np.asarray(base, dtype=np.float32))
    build_s = time.perf_counter() - t_build
    after = process.memory_info().rss
    for ef in EFS:
        index.hnsw.efSearch = ef
        # Warm-up excluded from latency.
        index.search(np.asarray(query[:min(10, len(query))], dtype=np.float32), K)
        lat = []
        observed = []
        # Batched calls avoid Python wrapper churn while per-query calls retain
        # latency observations on the same frozen index.
        batch_start = time.perf_counter()
        _, batch_ids = index.search(np.asarray(query, dtype=np.float32), K)
        batch_total_ms = (time.perf_counter() - batch_start) * 1000
        for q in np.asarray(query, dtype=np.float32):
            start = time.perf_counter()
            _, ids = index.search(q[None, :], K)
            lat.append((time.perf_counter() - start) * 1000)
            observed.append(ids[0])
        recall = float(np.mean([len(set(a.tolist()) & set(b.tolist())) / K for a, b in zip(exact_ids, observed)]))
        row = {"efSearch": ef, "M": 32, "efConstruction": 200,
               "index_build_seconds": build_s, "rss_before_mb": before / 2**20,
               "rss_after_mb": after / 2**20, "rss_delta_mb": max(0.0, (after-before)/2**20),
               "query_latency_ms_p50": float(np.percentile(lat, 50)),
               "query_latency_ms_p95": float(np.percentile(lat, 95)),
               "query_latency_ms_p99": float(np.percentile(lat, 99)),
               "qps": float(len(query) / max(sum(lat)/1000, 1e-12)),
               "ann_recall_at_20_vs_exact": recall,
               "batch_query_total_ms": batch_total_ms,
               "candidate_recall_at_20": None, "end_to_end_f1": None,
               "labelled_pair_eval": "not available for synthetic index; real label metrics are reported separately"}
        out["efSearch"][str(ef)] = row
    del index
    return out


def main():
    outroot = ROOT / "results_v3" / "faiss"
    outroot.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "data" / "cache_emb"
    # 500 independent queries drawn from the frozen real embedding cache.
    real_source = np.load(cache / "text_25f9b95d4e2c16de.npy", mmap_mode="r")
    rng = np.random.default_rng(12026)
    perm = rng.permutation(len(real_source))
    centers = norm(np.asarray(real_source[perm[:128]], dtype=np.float32))
    query = norm(np.asarray(real_source[perm[128:128+Q]], dtype=np.float32))
    summary = {"protocol": {"backend": "faiss.IndexHNSWFlat", "faiss_version": faiss.__version__,
                             "query_count_synthetic": Q, "top_k": K, "sizes": SIZES,
                             "efSearch": EFS, "M": 32, "efConstruction": 200,
                             "remote_api_calls": 0,
                             "synthetic_distribution": "128 centres from real frozen 384-D text embeddings + Gaussian sigma=0.05 and L2 normalization",
                             "validation_note": "candidate recall and end-to-end F1 cannot be identified on synthetic unlabeled data"},
               "synthetic": {}}
    for n in SIZES:
        base, path = gen(rng, centers, n)
        summary["synthetic"][str(n)] = run_index(f"clustered_{n}", base, query)
        summary["synthetic"][str(n)]["data_sha256"] = sha256_file(path)
        summary["synthetic"][str(n)]["memmap_path"] = str(path)
        print(f"FAISS synthetic {n} complete", flush=True)
        del base
    (outroot / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("FAISS Stage 1 benchmark complete")


if __name__ == "__main__":
    main()

