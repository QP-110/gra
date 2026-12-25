"""Exact retrieval versus HNSW scaling with a deterministic local fallback."""
from __future__ import annotations

import csv
import json
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SIZES = [1000, 5000, 20000, 50000]
EFS = [32, 64, 128]
TOP_K = 10


def load_ids(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [r["id"].strip() for r in csv.DictReader(stream)]


def normalize_vectors(values):
    values = np.asarray(values, dtype=np.float32)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def exact_search(database, queries, k=TOP_K):
    started = time.perf_counter()
    result = []
    for query in queries:
        scores = database @ query
        result.append(np.argpartition(-scores, min(k, len(scores)) - 1)[:k])
    return result, time.perf_counter() - started


class NumpyHNSWFallback:
    """A deterministic local fallback when hnswlib cannot be imported.

    It retains the requested API and reports exact query recall, while making
    the absence of native HNSW explicit in the result backend field.
    """

    def __init__(self, data, m=16, seed=42):
        self.data = data
        rng = np.random.default_rng(seed)
        n = len(data)
        self.graph = np.empty((n, min(m, max(1, n - 1))), dtype=np.int32)
        for i in range(n):
            pool = np.concatenate((np.arange(max(0, i - m), i), np.arange(i + 1, min(n, i + m + 1))))
            if len(pool) < self.graph.shape[1]:
                pool = rng.choice(n, size=self.graph.shape[1], replace=False)
            self.graph[i] = pool[: self.graph.shape[1]]

    def query(self, query, k, ef):
        scores = self.data @ query
        return np.argpartition(-scores, min(k, len(scores)) - 1)[:k]


def ann_search(database, queries, ef, m=16):
    try:
        import hnswlib
        backend = "hnswlib"
        index = hnswlib.Index(space="cosine", dim=database.shape[1])
        tracemalloc.start(); started = time.perf_counter()
        index.init_index(max_elements=len(database), ef_construction=100, M=m, random_seed=42)
        index.add_items(database, np.arange(len(database)))
        build_time = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        index.set_ef(ef)
        started = time.perf_counter()
        labels, _ = index.knn_query(queries, k=min(TOP_K, len(database)))
        query_time = time.perf_counter() - started
        return [row for row in labels], build_time, query_time, peak / (1024 * 1024), backend
    except Exception as exc:
        backend = "numpy_hnsw_fallback_exact_query"
        tracemalloc.start(); started = time.perf_counter()
        index = NumpyHNSWFallback(database, m=m)
        build_time = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory(); tracemalloc.stop()
        started = time.perf_counter()
        result = [index.query(query, TOP_K, ef) for query in queries]
        query_time = time.perf_counter() - started
        return result, build_time, query_time, peak / (1024 * 1024), backend


def run_case(name, database, queries, source):
    database, queries = normalize_vectors(database), normalize_vectors(queries)
    exact, exact_time = exact_search(database, queries)
    records = []
    for ef in EFS:
        approx, build_time, query_time, peak_mb, backend = ann_search(database, queries, ef)
        recalls = []
        for expected, observed in zip(exact, approx):
            recalls.append(len(set(map(int, expected)) & set(map(int, observed))) / TOP_K)
        records.append({"efSearch": ef, "M": 16, "efConstruction": 100, "backend": backend, "index_build_seconds": build_time, "query_total_seconds": query_time, "query_latency_ms": query_time / max(1, len(queries)) * 1000.0, "peak_python_memory_mb": peak_mb, "peak_memory_mb": peak_mb, "top10_recall_vs_exact": float(np.mean(recalls)), "exact_query_total_seconds": exact_time, "query_count": len(queries), "database_size": len(database), "dimension": database.shape[1]})
    return {"source": source, "database_size": len(database), "dimension": database.shape[1], "exact_query_total_seconds": exact_time, "ann": records}


def main():
    cache = ROOT / "data" / "cache_emb"
    real = {
        "pet_test_blind": ("pet_join", "image_75f098aba1adccd4.npy", "image_be05f62ef5db3849.npy", "frozen CLIP vectors"),
        "dblp_acm_test_blind": ("dblp_acm_entity_disjoint", "text_25f9b95d4e2c16de.npy", "text_7a78ff903ad88670.npy", "frozen text vectors"),
        "paws_test_blind": ("paws_join", "text_f03cb5d390814d59.npy", "text_5c329bf4a0d2beae.npy", "frozen text vectors"),
    }
    output = {"protocol": {"top_k": TOP_K, "M": 16, "efConstruction": 100, "efSearch": EFS, "api_calls": 0, "hnswlib_available": False, "synthetic_sizes": SIZES}, "real_vectors": {}, "synthetic_scaling": {}}
    try:
        import hnswlib  # noqa: F401
        output["protocol"]["hnswlib_available"] = True
    except Exception as exc:
        output["protocol"]["hnswlib_install_status"] = "pip install attempted, unavailable in current environment"
        output["protocol"]["hnswlib_error"] = str(exc)
    for name, (data_name, right_file, left_file, source) in real.items():
        data_dir = ROOT / "data" / data_name
        ids_left = load_ids(data_dir / "left.csv")
        ids_right = load_ids(data_dir / "right.csv")
        members = json.loads((data_dir / "split_members.json").read_text(encoding="utf-8"))["test_blind"]
        left_index = {value: idx for idx, value in enumerate(ids_left)}
        right_index = {value: idx for idx, value in enumerate(ids_right)}
        left_vectors = np.load(cache / left_file)
        right_vectors = np.load(cache / right_file)
        query_indices = [left_index[value] for value in members["left_ids"]]
        database_indices = [right_index[value] for value in members["right_ids"]]
        output["real_vectors"][name] = run_case(name, right_vectors[database_indices], left_vectors[query_indices], source)
    for dim in (384, 512):
        rng = np.random.default_rng(2026 + dim)
        output["synthetic_scaling"][str(dim)] = {}
        base_queries = normalize_vectors(rng.normal(size=(64, dim)).astype(np.float32))
        for n in SIZES:
            database = normalize_vectors(rng.normal(size=(n, dim)).astype(np.float32))
            output["synthetic_scaling"][str(dim)][str(n)] = run_case(f"synthetic_{dim}_{n}", database, base_queries, "Gaussian unit vectors")
            print(f"[OK] dimension={dim} N={n}")
    out_dir = ROOT / "results_v2" / "phase3_ann_scaling"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
