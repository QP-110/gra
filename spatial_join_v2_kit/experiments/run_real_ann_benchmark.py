"""Real FAISS HNSW benchmark with clustered semantic-manifold expansion.

The ANN backend is always FAISS. Synthetic vectors are sampled around 128
unit-sphere centers selected from the real 384-D text embedding pool.
"""
from __future__ import annotations
import argparse, hashlib, json, os, platform, tempfile, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_v2/real_ann_benchmark"
EF_SEARCH = (32, 64, 128, 256)
M = 32
EF_CONSTRUCTION = 200
K = 10
SYNTHETIC_SIGMA = 0.05
N_CENTERS = 128


def rss_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1024**2
    except Exception:
        return None


def normalize(x):
    x = np.asarray(x, dtype="float32")
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def _rss_fields(before, after):
    delta = None if before is None or after is None else max(0.0, after - before)
    return {"index_rss_mb": after, "index_rss_delta_mb": delta}


def _hnsw(dim):
    import faiss
    idx = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
    idx.hnsw.efConstruction = EF_CONSTRUCTION
    return idx


def _measure_rows(name, source, n, dim, idx, truth, q, build_time, memory_fields, backend_version,
                  exact_search_time_s=None, self_query=False):
    rows = []
    for ef in EF_SEARCH:
        idx.hnsw.efSearch = ef
        idx.search(q[:2], K)
        lat, got = [], []
        for query_index, row in enumerate(q):
            t0 = time.perf_counter()
            # Real-data queries can overlap the source population. Search K+1
            # and remove that query's source ID before measuring its neighbors.
            _, ids = idx.search(row.reshape(1, -1), K + int(self_query))
            lat.append((time.perf_counter() - t0) * 1000.0)
            got.append([j for j in ids[0].tolist() if not self_query or j != query_index][:K])
        got = np.asarray(got)
        recall = float(np.mean([len(set(a) & set(b)) / K for a, b in zip(truth, got)]))
        total_s = sum(lat) / 1000.0
        row = {
            "dataset": name,
            "source": source,
            "N": int(n),
            "dim": int(dim),
            "M": M,
            "efConstruction": EF_CONSTRUCTION,
            "efSearch": ef,
            "query_count": int(len(q)),
            "build_time_s": float(build_time),
            "hnsw_build_time_s": float(build_time),
            **memory_fields,
            "hnsw_index_rss_delta_mb": memory_fields.get("index_rss_delta_mb"),
            "exact_search_time_s": exact_search_time_s,
            "data_gen_time_s": 0.0,
            "hnsw_query_latency_ms": {"p50": float(np.percentile(lat, 50)),
                                      "p95": float(np.percentile(lat, 95)),
                                      "p99": float(np.percentile(lat, 99))},
            "recall_at_10": recall,
            "qps": float(len(q) / max(total_s, 1e-12)),
            "latency_ms_p50": float(np.percentile(lat, 50)),
            "latency_ms_p95": float(np.percentile(lat, 95)),
            "latency_ms_p99": float(np.percentile(lat, 99)),
            "backend": "faiss.IndexHNSWFlat",
            "faiss_version": backend_version,
        }
        rows.append(row)
    return rows


def bench_real(name, path):
    import faiss
    x = normalize(np.load(path))
    q_count = min(64, max(1, len(x) // 5))
    q = x[:q_count]
    base = x[q_count:]
    if len(base) < K:
        raise ValueError(f"not enough base vectors after held-out query split for {name}")
    exact = faiss.IndexFlatIP(x.shape[1])
    exact.add(base)
    t_exact = time.perf_counter()
    _, truth = exact.search(q, K)
    exact_search_time = time.perf_counter() - t_exact
    before = rss_mb()
    t0 = time.perf_counter()
    idx = _hnsw(x.shape[1])
    idx.add(base)
    build = time.perf_counter() - t0
    after = rss_mb()
    fields = _rss_fields(before, after)
    return _measure_rows(
        name, str(path.relative_to(ROOT.parent)), len(base), x.shape[1], idx,
        truth, q, build, fields, faiss.__version__, exact_search_time_s=exact_search_time,
        self_query=False
    )


def choose_centers(pool, n_centers=N_CENTERS):
    pool = normalize(pool)
    if len(pool) < n_centers:
        raise ValueError(f"center pool has {len(pool)} vectors, need {n_centers}")
    # Deterministic farthest-point selection gives broader spherical coverage
    centers = [0]
    best = 1.0 - np.asarray(pool @ pool[0], dtype=np.float32)
    for _ in range(1, n_centers):
        nxt = int(np.argmax(best))
        centers.append(nxt)
        dist = 1.0 - np.asarray(pool @ pool[nxt], dtype=np.float32)
        best = np.minimum(best, dist)
    return normalize(pool[np.asarray(centers)])


def sample_clustered(rng, centers, count, sigma=SYNTHETIC_SIGMA):
    ids = rng.integers(0, len(centers), size=count)
    noise = rng.standard_normal((count, centers.shape[1]), dtype=np.float32)
    return normalize(centers[ids] + np.float32(sigma) * noise)


def bench_synthetic_stream(name, dim, n, centers, seed=42, sigma=SYNTHETIC_SIGMA):
    """Build clustered semantic-manifold vectors in bounded memory."""
    import faiss
    if centers.shape[1] != dim:
        raise ValueError(f"center dimension {centers.shape[1]} != requested {dim}")
    rng = np.random.default_rng(seed + n + dim)
    q = sample_clustered(rng, centers, 64, sigma)
    # Generate first, then time HNSW construction in isolation. This keeps
    # generation/memmap and exact-search costs out of hnsw_build_time_s/RSS.
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(prefix="ann_vec_", suffix=".dat", delete=False, dir=OUT) as f:
            temp_path = f.name
        mm = np.memmap(temp_path, dtype="float32", mode="w+", shape=(n, dim))
        chunk = 5000
        t_gen = time.perf_counter()
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            mm[start:end] = sample_clustered(rng, centers, end - start, sigma)
        mm.flush()
        data_gen_time = time.perf_counter() - t_gen
        # Fault the memmap pages into RSS before the HNSW memory baseline so
        # subsequent input reads are not misattributed to the index allocation.
        _ = float(np.asarray(mm[:, 0]).sum())
        idx = _hnsw(dim)
        before = rss_mb()
        t_build = time.perf_counter()
        for start in range(0, n, chunk):
            idx.add(np.asarray(mm[start:min(n, start + chunk)]))
        build = time.perf_counter() - t_build
        after = rss_mb()
        fields = _rss_fields(before, after)
        fields["hnsw_index_serialized_size_mb"] = float(len(faiss.serialize_index(idx)) / 1024**2)
        # Exact index construction/search are separately measured and excluded
        # from the HNSW build time and RSS delta.
        exact = faiss.IndexFlatIP(dim)
        exact_build_start = time.perf_counter()
        exact.add(np.asarray(mm))
        exact_build_time = time.perf_counter() - exact_build_start
        exact_search_start = time.perf_counter()
        _, truth = exact.search(q, K)
        exact_search_time = time.perf_counter() - exact_search_start
        source = "synthetic_clustered_manifold_from_real_384d_text_pool"
        rows = _measure_rows(name, source, n, dim, idx, truth, q, build, fields,
                             faiss.__version__, exact_search_time_s=exact_search_time)
        for row in rows:
            row["data_gen_time_s"] = float(data_gen_time)
            row["exact_index_build_time_s"] = float(exact_build_time)
            row["hnsw_index_rss_delta_mb"] = row["index_rss_delta_mb"]
            row["generation"] = {
                "method": "unit_sphere_center_plus_gaussian_then_l2_normalize",
                "center_source": "DBLP-ACM+PAWS 384D cached text embeddings",
                "num_centers": N_CENTERS,
                "sigma": sigma,
                "seed": seed + n + dim,
            }
        return rows
    finally:
        try:
            del mm
        except UnboundLocalError:
            pass
        if temp_path:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass


def load_text_pool(cache):
    paths = [cache / "text_7a78ff903ad88670.npy", cache / "text_5c329bf4a0d2beae.npy"]
    arrays = [normalize(np.load(p)) for p in paths if p.exists()]
    if not arrays:
        raise FileNotFoundError("no 384-D DBLP-ACM/PAWS text embedding cache found")
    dim = arrays[0].shape[1]
    if any(a.shape[1] != dim for a in arrays):
        raise ValueError("text embedding cache dimensions do not agree")
    return normalize(np.concatenate(arrays, axis=0))


def main():
    import faiss
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--synthetic-only", action="store_true")
    ap.add_argument("--synthetic-n", type=int, default=None)
    ap.add_argument("--synthetic-dim", type=int, default=384)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    cache = ROOT / "data/cache_emb"
    rows, errors = [], []
    real = [
        ("dblp_acm_text", cache / "text_7a78ff903ad88670.npy"),
        ("paws_text", cache / "text_5c329bf4a0d2beae.npy"),
        ("pet_clip", cache / "image_be05f62ef5db3849.npy"),
    ]
    if not args.synthetic_only:
        for name, path in real:
            if path.exists():
                rows.extend(bench_real(name, path))
    generation = None
    if not args.skip_synthetic:
        pool = load_text_pool(cache)
        if args.synthetic_dim != pool.shape[1]:
            raise ValueError(f"synthetic_dim={args.synthetic_dim} but real text pool is {pool.shape[1]}D")
        centers = choose_centers(pool, N_CENTERS)
        generation = {
            "method": "unit_sphere_center_plus_gaussian_then_l2_normalize",
            "center_source": "DBLP-ACM+PAWS 384D cached text embeddings",
            "num_centers": N_CENTERS,
            "sigma": SYNTHETIC_SIGMA,
            "pool_size": int(len(pool)),
            "pool_dim": int(pool.shape[1]),
        }
        sizes = (args.synthetic_n,) if args.synthetic_n else (10000, 100000, 500000)
        for n in sizes:
            try:
                rows.extend(bench_synthetic_stream(f"synthetic_{args.synthetic_dim}d", args.synthetic_dim, n, centers))
            except Exception as exc:
                errors.append({"N": n, "dim": args.synthetic_dim, "error_type": type(exc).__name__, "error": str(exc)})
    summary = {
        "status": "completed" if not errors else "completed_with_failures",
        "backend": "faiss",
        "faiss_version": faiss.__version__,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "normalization": "L2 normalized inner product cosine",
        "parameters": {"M": M, "efConstruction": EF_CONSTRUCTION, "efSearch": list(EF_SEARCH), "k": K},
        "synthetic_generation": generation,
        "rows": rows,
        "errors": errors,
    }
    out = OUT / "ann_benchmark_summary.json"
    backup = OUT / "ann_benchmark_summary.pre_measurement_fix.json"
    if out.exists() and not backup.exists():
        backup.write_bytes(out.read_bytes())
    serialized = json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    out.write_text(serialized, encoding="utf-8")
    # Keep the concise canonical filename requested by the experiment handoff.
    (OUT / "summary.json").write_text(serialized, encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    fonts = {fm.FontProperties(fname=x).get_name(): x for x in fm.findSystemFonts()}
    for wanted in ("SimHei", "Noto Sans CJK SC", "Microsoft YaHei", "WenQuanYi Micro Hei"):
        if wanted in fonts:
            matplotlib.rcParams["font.family"] = [wanted]
            break
    matplotlib.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(9, 5))
    for ds in sorted({r["dataset"] for r in rows}):
        rr = [r for r in rows if r["dataset"] == ds and r["source"].startswith("synthetic")]
        if rr:
            rr.sort(key=lambda x: (x["N"], x["efSearch"]))
            # Plot ef=128 for the scaling curve, with Chinese labels.
            rr = [r for r in rr if r["efSearch"] == 128]
            if rr:
                ax.plot([r["N"] for r in rr], [r["latency_ms_p50"] for r in rr], marker="o", label=f"{ds}（ef=128）")
    ax.set_xscale("log")
    ax.set_xticks([10000, 100000, 500000], labels=["10k", "100k", "500k"])
    ax.set_xlabel("索引规模 N")
    ax.set_ylabel("单查询 P50 延迟（毫秒）")
    ax.set_title("真实 FAISS HNSW 延迟扩展性")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_ann_scaling.png", dpi=240)
    plt.close(fig)
    print(out)
    print(json.dumps({"rows": len(rows), "faiss_version": faiss.__version__, "errors": errors}, ensure_ascii=False))


if __name__ == "__main__":
    main()
