"""Pet VLM review sample with DeepSeek Thinking disabled and blind scoring."""
from __future__ import annotations
import base64, csv, hashlib, json, os, random, re, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_v2/pet_real_vlm_sample"
PRED_FILE = OUT / "pet_real_vlm_predictions.jsonl"
MAX_SAMPLE = 200
SEED = 42
MAX_RETRIES = 3
MAX_WORKERS = 4
PROBE_PAIR = ("tr_954", "tr_977")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric(pred, truth):
    p, y = np.asarray(pred, bool), np.asarray(truth, bool)
    tp, fp, fn = int((p & y).sum()), int((p & ~y).sum()), int((~p & y).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"accuracy": float((p == y).mean()) if len(y) else 0.0, "precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "count": len(y)}


def image_data_url(path):
    from PIL import Image
    import io
    im = Image.open(path).convert("RGB")
    im.thumbnail((384, 384))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def image_messages(path_a, path_b):
    return [{"role": "user", "content": [
        {"type": "text", "text": "Compare the two pet images. Reply with exactly one token: MATCH if they show the same pet breed, otherwise NO_MATCH."},
        {"type": "image_url", "image_url": {"url": image_data_url(path_a), "detail": "low"}},
        {"type": "image_url", "image_url": {"url": image_data_url(path_b), "detail": "low"}},
    ]}]


class VLMResponseError(ValueError):
    def __init__(self, message, diagnostics=None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


def error_details(exc):
    status = getattr(exc, "status_code", None)
    if status is None:
        response = getattr(exc, "response", None)
        status = getattr(response, "status_code", None) if response is not None else None
    return status, str(exc)


def parse_match_token(content):
    text = (content or "").strip().upper()
    match = re.match(r"^(MATCH|NO_MATCH)(?:\\b|\\s|[.,!?;:]|$)", text)
    return match.group(1) if match else None


def call_once(client, model, path_a, path_b):
    t0 = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        max_tokens=32,
        extra_body={"thinking": {"type": "disabled"}},
        messages=image_messages(path_a, path_b),
    )
    latency = (time.perf_counter() - t0) * 1000.0
    choice = response.choices[0]
    message = choice.message
    content = getattr(message, "content", None) or ""
    reasoning = getattr(message, "reasoning_content", None)
    finish_reason = getattr(choice, "finish_reason", None)
    token = parse_match_token(content)
    diagnostics = {
        "finish_reason": finish_reason,
        "reasoning_content_present": bool(reasoning),
        "reasoning_content_preview": str(reasoning)[:500] if reasoning else "",
        "content_raw": str(content),
    }
    if token is None:
        raise VLMResponseError(f"invalid VLM output {content!r}, expected MATCH or NO_MATCH", diagnostics)
    usage = getattr(response, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0) if usage else 0
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0) if usage else 0
    total_tokens = int(getattr(usage, "total_tokens", prompt_tokens + completion_tokens) or (prompt_tokens + completion_tokens)) if usage else prompt_tokens + completion_tokens
    return {
        "pred": token == "MATCH", "raw": token, "content_raw": str(content),
        "status": "ok", "latency_ms": round(latency, 2),
        "finish_reason": finish_reason, "reasoning_content_present": bool(reasoning),
        "reasoning_content_preview": str(reasoning)[:500] if reasoning else "",
        "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
        "total_tokens": total_tokens, "in_tok": prompt_tokens, "out_tok": completion_tokens,
    }, diagnostics


def run_with_retry(client, model, lid, rid, path_a, path_b, probe=False):
    last_error, status_code, diagnostics = "", None, {}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            rec, diagnostics = call_once(client, model, path_a, path_b)
            rec.update({"left_id": lid, "right_id": rid, "attempts": attempt, "probe": probe})
            return rec, None
        except Exception as exc:
            status_code, last_error = error_details(exc)
            diagnostics = getattr(exc, "diagnostics", diagnostics)
            if attempt < MAX_RETRIES:
                time.sleep(0.5 * (2 ** (attempt - 1)))
    rec = {"left_id": lid, "right_id": rid, "pred": False, "raw": "", "content_raw": diagnostics.get("content_raw", ""), "status": f"error:{last_error[:300]}", "attempts": MAX_RETRIES, "probe": probe, "latency_ms": 0.0, "finish_reason": diagnostics.get("finish_reason"), "reasoning_content_present": diagnostics.get("reasoning_content_present", False), "reasoning_content_preview": diagnostics.get("reasoning_content_preview", ""), "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "in_tok": 0, "out_tok": 0}
    return rec, {"http_status": status_code, "error": last_error, **diagnostics}


def load_frozen_rows():
    path = ROOT / "results_v2/pet_test_blind_frozen/pet_test_blind_predictions.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def review_rows_from_frozen(frozen_rows):
    rows = []
    for d in frozen_rows:
        for c in d.get("scored_candidates", []):
            if c.get("decisions", {}).get("0.05", {}).get("calibrated_platt") == "review":
                rows.append((str(d["left_id"]), str(c["right_id"]), float(c.get("platt_probability", 0.0))))
    return sorted(rows, key=lambda x: (x[2], x[0], x[1]))


def stratified_sample(rows, probe_pair):
    if len(rows) <= MAX_SAMPLE:
        return rows
    rng = random.Random(SEED)
    indices = np.array_split(np.arange(len(rows)), 10)
    chosen = [rng.choice(list(bucket)) for bucket in indices if len(bucket)]
    probe_index = next((i for i, x in enumerate(rows) if x[:2] == probe_pair), None)
    chosen_set = set(chosen)
    if probe_index is not None and probe_index not in chosen_set:
        # Keep the probe in the sample and replace one draw from its quantile bucket.
        bucket_id = min(9, (probe_index * 10) // len(rows))
        bucket = [int(x) for x in indices[bucket_id] if int(x) in chosen_set]
        chosen_set.remove(bucket[-1] if bucket else chosen[-1])
        chosen_set.add(probe_index)
    remaining = [i for i in range(len(rows)) if i not in chosen_set]
    need = MAX_SAMPLE - len(chosen_set)
    if need > 0:
        chosen_set.update(rng.sample(remaining, need))
    return [rows[i] for i in sorted(chosen_set)[:MAX_SAMPLE]]


def load_image_paths():
    result = {}
    for filename in ("left.csv", "right.csv"):
        with (ROOT / "data/pet_join" / filename).open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                result[str(row["id"])] = row["payload"]
    return result


def read_truth():
    truth = {}
    with (ROOT / "data/pet_join/test_blind.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            truth[(row["left_id"], row["right_id"])] = int(row["label"])
    return truth


def _metric_from_counts(tp, fp, fn, n, gt_positive):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / gt_positive if gt_positive else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    def count_value(x):
        value=float(x)
        return int(round(value)) if abs(value-round(value))<1e-10 else value
    return {"precision": float(precision), "recall": float(recall), "f1": float(f1),
            "tp": count_value(tp), "fp": count_value(fp), "fn": count_value(fn), "prediction_count": int(n),
            "ground_truth_positive_count": int(gt_positive)}


def estimate_end_to_end(frozen_rows, sampled_records, truth, n_boot=2000):
    """Estimate routing F1 with exact first-order weights for the historical draw.

    The completed sample was drawn by one random item in each contiguous
    ``numpy.array_split`` index bucket, forced inclusion of the connectivity
    probe (replacing one first-stage pick), then an SRS of the remaining slots.
    We reconstruct and verify that design, use inverse marginal inclusion
    probabilities for sampled Review predictions, and keep all true labels as
    denominators. This is a finite-candidate estimate, not a new-dataset CI.
    """
    candidates = []
    for d in frozen_rows:
        lid = str(d["left_id"])
        for c in d.get("scored_candidates", []):
            rid = str(c["right_id"])
            candidates.append({"key": (lid, rid), "y": int(truth.get((lid, rid), 0)),
                               "p": float(c.get("platt_probability", 0.0)),
                               "decision": c.get("decisions", {}).get("0.05", {}).get("calibrated_platt", "review")})
    sampled = {(str(r["left_id"]), str(r["right_id"])): r for r in sampled_records if r.get("status") == "ok"}
    reviews = [c for c in candidates if c["decision"] == "review"]
    if not reviews:
        raise ValueError("Frozen Pet candidate set has no Review rows")
    reviews.sort(key=lambda c: (c["p"], c["key"][0], c["key"][1]))
    if len(sampled) != min(MAX_SAMPLE, len(reviews)):
        raise ValueError("Completed sample size does not match frozen Review population")
    review_keys = [c["key"] for c in reviews]
    n_review = len(review_keys)
    if n_review > MAX_SAMPLE:
        rng_replay = random.Random(SEED)
        buckets = np.array_split(np.arange(n_review), 10)
        selected = [rng_replay.choice(list(bucket)) for bucket in buckets if len(bucket)]
        probe_index = next((i for i, key in enumerate(review_keys) if key == PROBE_PAIR), None)
        if probe_index is None:
            raise ValueError("Probe is not in the frozen Review population")
        chosen = set(selected)
        if probe_index not in chosen:
            bucket_id = min(9, (probe_index * 10) // n_review)
            bucket = [int(x) for x in buckets[bucket_id] if int(x) in chosen]
            chosen.remove(bucket[-1] if bucket else selected[-1])
            chosen.add(probe_index)
        remaining = [i for i in range(n_review) if i not in chosen]
        chosen.update(rng_replay.sample(remaining, MAX_SAMPLE-len(chosen)))
        designed_keys = {review_keys[i] for i in chosen}
        if designed_keys != set(sampled):
            raise ValueError("Preserved VLM JSONL sample does not match reproducible seed-42 draw")
    else:
        probe_index = next((i for i, key in enumerate(review_keys) if key == PROBE_PAIR), None)
        designed_keys = set(review_keys)
        if designed_keys != set(sampled):
            raise ValueError("Preserved VLM JSONL is not the full Review population")
    if not set(sampled).issubset(set(review_keys)):
        raise ValueError("Sampled VLM predictions do not align with frozen Review candidates")
    inclusion = {}
    if n_review <= MAX_SAMPLE:
        inclusion = {key: 1.0 for key in review_keys}
    else:
        bucket_of = {}
        for bucket_id, bucket in enumerate(np.array_split(np.arange(n_review), 10)):
            for ix in bucket: bucket_of[int(ix)] = bucket_id
        probe_bucket = bucket_of[probe_index]
        replacement_bucket = min(9, (probe_index * 10) // n_review)
        bucket_sizes = [len(x) for x in np.array_split(np.arange(n_review), 10)]
        fill_probability = (MAX_SAMPLE-10)/(n_review-10)
        for i,key in enumerate(review_keys):
            if i == probe_index:
                pi=1.0
            else:
                b=bucket_of[i]; size=bucket_sizes[b]
                if b == replacement_bucket:
                    first=0.0 if b == probe_bucket else (1.0/size/bucket_sizes[probe_bucket])
                else:
                    first=1.0/size
                pi=first+(1.0-first)*fill_probability
            inclusion[key]=pi
    if any(inclusion[k] <= 0 for k in sampled):
        raise ValueError("Non-positive inclusion probability in completed VLM sample")

    fixed_accept_tp = sum(c["y"] for c in candidates if c["decision"] == "accept")
    fixed_accept_fp = sum(1 - c["y"] for c in candidates if c["decision"] == "accept")
    fixed_reject_fn = sum(c["y"] for c in candidates if c["decision"] == "reject")
    candidate_gt = sum(c["y"] for c in candidates)
    full_gt = len(truth)
    full_gt_positive = sum(truth.values())
    outside_fn = full_gt_positive - candidate_gt
    if outside_fn < 0:
        raise ValueError("Candidate positives exceed full test ground-truth positives")

    sampled_contrib=[]
    for key,r in sampled.items():
        y=int(truth.get(key,0));pred=int(bool(r["pred"]));w=1.0/inclusion[key]
        sampled_contrib.append((w*pred*y,w*pred*(1-y),w*(1-pred)*y))
    review_tp,review_fp,review_fn=np.sum(np.asarray(sampled_contrib,dtype=float),axis=0)
    tp,fp,fn=fixed_accept_tp+review_tp,fixed_accept_fp+review_fp,fixed_reject_fn+review_fn
    point_candidate = _metric_from_counts(tp, fp, fn, len(candidates), candidate_gt)
    point_full = _metric_from_counts(tp, fp, fn + outside_fn, len(candidates), full_gt_positive)
    rng = np.random.default_rng(SEED)
    boots_candidate, boots_full = [], []
    for _ in range(n_boot):
        # Poisson multiplier bootstrap for the inverse-probability weighted
        # sample. The certainty-included probe remains fixed in every replicate.
        mult=rng.poisson(1.0,size=len(sampled_contrib)).astype(float)
        if PROBE_PAIR in sampled:
            probe_pos=list(sampled).index(PROBE_PAIR)
            mult[probe_pos]=1.0
        contrib=np.asarray(sampled_contrib,dtype=float)*mult[:,None]
        rtp,rfp,rfn=contrib.sum(axis=0)
        btp,bfp,bfn=fixed_accept_tp+rtp,fixed_accept_fp+rfp,fixed_reject_fn+rfn
        boots_candidate.append(_metric_from_counts(btp, bfp, bfn, len(candidates), candidate_gt))
        boots_full.append(_metric_from_counts(btp, bfp, bfn + outside_fn, len(candidates), full_gt_positive))

    def with_ci(point, draws):
        result = dict(point)
        result["bootstrap_95ci"] = {key: [float(np.quantile([x[key] for x in draws], .025)),
                                          float(np.quantile([x[key] for x in draws], .975))]
                                    for key in ("precision", "recall", "f1")}
        return result

    candidate_oracle_tp = candidate_gt - fixed_reject_fn
    candidate_oracle = _metric_from_counts(candidate_oracle_tp, 0, fixed_reject_fn,
                                           len(candidates), candidate_gt)
    full_all_candidate_oracle = _metric_from_counts(candidate_gt, 0, outside_fn,
                                                     len(candidates), full_gt_positive)
    full_alpha_oracle = _metric_from_counts(candidate_oracle_tp, 0,
                                             fixed_reject_fn + outside_fn,
                                             len(candidates), full_gt_positive)
    return {
        "candidate_level_e2e_estimate": with_ci(point_candidate, boots_candidate),
        "full_dataset_e2e_estimate": with_ci(point_full, boots_full),
        "mock_oracle_upper_bound": {
            "candidate_level_alpha_0.05": candidate_oracle,
            "full_dataset_alpha_0.05": full_alpha_oracle,
            "full_dataset_all_candidates_reviewed": full_all_candidate_oracle,
            "denominator_note": "full_dataset uses all test rows and all 1,332 GT positives; candidate-out positives and alpha=0.05 AutoReject positives are FN",
        },
        "estimation_protocol": {
            "sampling_design": "seed-42 one random row per contiguous array_split index bucket, force probe by replacing a first-stage pick if absent, then uniform sample of remaining slots; not probability-quantile stratification",
            "n_boot": n_boot, "seed": SEED,
            "weight_formula": "pi_i = p_i(first-stage survives) + (1-p_i)*190/(N_review-10); Horvitz-Thompson TP_review=sum_i y_i*pred_i/pi_i; FP_review=sum_i(1-y_i)*pred_i/pi_i; FN_review=sum_i y_i*(1-pred_i)/pi_i; probe pi=1",
            "bootstrap": "Poisson(1) multiplier bootstrap over inverse-inclusion-weighted sampled rows, probe fixed as a certainty unit; percentile 2.5/97.5 CI; approximate design-based uncertainty",
            "sampling_design_validation": "reconstructed seed-42 selected pair set exactly equals the preserved prediction JSONL keys",
            "full_dataset_denominator": full_gt,
            "full_dataset_positive_count": full_gt_positive,
            "candidate_count": len(candidates), "candidate_positive_count": candidate_gt,
            "candidate_out_positive_fn": outside_fn, "auto_reject_positive_fn": fixed_reject_fn,
            "review_population": len(reviews), "review_sample_observed": len(sampled),
            "review_inclusion_probability_min": float(min(inclusion[k] for k in sampled)),
            "review_inclusion_probability_max": float(max(inclusion[k] for k in sampled)),
        },
    }


def main():
    if "--offline-recompute" in sys.argv:
        offline_recompute_estimates()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    explicit_key = os.getenv("VLM_API_KEY")
    fallback_key = os.getenv("DEEPSEEK_API_KEY")
    fallback = not explicit_key and bool(fallback_key)
    key = explicit_key or fallback_key
    base = os.getenv("VLM_BASE_URL") or ("https://api.deepseek.com" if fallback else None)
    model = os.getenv("VLM_MODEL") or ("deepseek-flash" if fallback else None)
    summary = {"protocol": {"dataset": "Oxford-IIIT Pet", "sample_seed": SEED, "max_sample": MAX_SAMPLE, "label_blind_enforced": True, "probe_before_batch": True, "image_detail": "low", "thinking": "disabled", "max_tokens": 32}, "status": None, "credential_source": "DEEPSEEK_API_KEY fallback" if fallback else "VLM_API_KEY", "base_url": base, "model": model}
    if not (key and base and model):
        summary.update({"status": "skipped_missing_api_key", "real_vlm_called": False})
        (OUT / "pet_real_vlm_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2)); return

    frozen_rows = load_frozen_rows()
    all_reviews = review_rows_from_frozen(frozen_rows)
    paths = load_image_paths()
    probe_l, probe_r = PROBE_PAIR
    if not any(x[:2] == PROBE_PAIR for x in all_reviews):
        raise RuntimeError(f"required probe pair {PROBE_PAIR} is absent from Review candidates")
    from openai import OpenAI
    client = OpenAI(api_key=key, base_url=base, max_retries=0)
    started = time.perf_counter()
    probe, probe_error = run_with_retry(client, model, probe_l, probe_r, paths[probe_l], paths[probe_r], probe=True)
    summary["probe"] = {"left_id": probe_l, "right_id": probe_r, "attempts": probe.get("attempts"), "status": probe.get("status"), "http_status": probe_error.get("http_status") if probe_error else None, "error": probe_error.get("error") if probe_error else None, "raw": probe.get("raw", ""), "content_raw": probe.get("content_raw", ""), "finish_reason": probe.get("finish_reason"), "reasoning_content_present": probe.get("reasoning_content_present", False), "reasoning_content_preview": probe.get("reasoning_content_preview", ""), "latency_ms": probe.get("latency_ms", 0.0)}
    if probe.get("status") != "ok":
        summary.update({"status": "probe_failed", "real_vlm_called": True, "api_calls": probe.get("attempts", MAX_RETRIES), "failed_calls": 1, "retries": max(0, probe.get("attempts", 1) - 1), "error_http_status": probe_error.get("http_status") if probe_error else None, "error": probe_error.get("error") if probe_error else probe.get("status")})
        (OUT / "pet_real_vlm_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2)); return

    sampled_rows = stratified_sample(all_reviews, PROBE_PAIR)
    if len(sampled_rows) != min(MAX_SAMPLE, len(all_reviews)):
        raise RuntimeError(f"sample size invariant failed: {len(sampled_rows)}")
    sample_keys = {x[:2] for x in sampled_rows}
    cached = {}
    if PRED_FILE.exists():
        for line in PRED_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                key_pair = (str(rec["left_id"]), str(rec["right_id"]))
                if key_pair in sample_keys and rec.get("model") == model and rec.get("thinking") == "disabled" and rec.get("max_tokens") == 32 and rec.get("status") == "ok":
                    cached[key_pair] = rec
    probe["model"], probe["thinking"], probe["max_tokens"] = model, "disabled", 32
    cached[PROBE_PAIR] = probe
    # Rewrite only compatible records, then append newly completed calls.
    with PRED_FILE.open("w", encoding="utf-8") as f:
        for rec in cached.values(): f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    api_calls = probe.get("attempts", 1)
    retries = max(0, probe.get("attempts", 1) - 1)
    failed = 0
    missing = [x for x in sampled_rows if x[:2] not in cached]
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool, PRED_FILE.open("a", encoding="utf-8") as f:
        futures = {pool.submit(run_with_retry, client, model, lid, rid, paths[lid], paths[rid], False): (lid, rid) for lid, rid, _ in missing}
        for future in as_completed(futures):
            rec, _ = future.result()
            rec["model"], rec["thinking"], rec["max_tokens"] = model, "disabled", 32
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
            cached[(rec["left_id"], rec["right_id"])] = rec
            api_calls += rec.get("attempts", 1); retries += max(0, rec.get("attempts", 1) - 1); failed += int(rec.get("status") != "ok")
    records = [cached[x[:2]] for x in sampled_rows]
    prediction_sha256 = sha(PRED_FILE)
    # Blind lock: test_blind.csv is opened only after all sampled predictions and hash are complete.
    truth = read_truth()
    labels = [truth.get((r["left_id"], r["right_id"]), 0) for r in records]
    preds = [r.get("pred", False) for r in records]
    latencies = [r.get("latency_ms", 0.0) for r in records if r.get("latency_ms", 0.0) > 0]
    review_metrics = metric(preds, labels)
    endpoint = estimate_end_to_end(frozen_rows, records, truth, n_boot=2000)
    prompt_tokens = sum(r.get("prompt_tokens", r.get("in_tok", 0)) for r in records)
    completion_tokens = sum(r.get("completion_tokens", r.get("out_tok", 0)) for r in records)
    sample_metrics = {**review_metrics, "prompt_tokens": prompt_tokens,
                      "completion_tokens": completion_tokens,
                      "total_tokens": prompt_tokens + completion_tokens,
                      "latency_ms_p50": float(np.quantile(latencies,.50)) if latencies else 0.0,
                      "latency_ms_p95": float(np.quantile(latencies,.95)) if latencies else 0.0,
                      "latency_ms_p99": float(np.quantile(latencies,.99)) if latencies else 0.0,
                      "denominator_note": "200-row Review sample metrics only"}
    summary.update({"status": "completed_with_failures" if failed else "completed", "real_vlm_called": True, "sample_count": len(records), "completed_count": len(records), "prediction_sha256": prediction_sha256, "review_sample_metrics": sample_metrics, **endpoint, "api_calls": api_calls, "failed_calls": failed, "retries": retries, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens, "wall_clock_s": time.perf_counter() - started, "latency_ms_p50": sample_metrics["latency_ms_p50"], "latency_ms_p95": sample_metrics["latency_ms_p95"], "latency_ms_p99": sample_metrics["latency_ms_p99"], "estimated_cost_usd": None, "cost_note": "未提供模型计费单价，保留真实 token 账本。"})
    (OUT / "pet_real_vlm_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def offline_recompute_estimates():
    """Re-score the already completed VLM JSONL without making API calls."""
    OUT.mkdir(parents=True, exist_ok=True)
    pred_path = PRED_FILE
    summary_path = OUT / "pet_real_vlm_summary.json"
    frozen_path = ROOT / "results_v2/pet_test_blind_frozen/pet_test_blind_predictions.jsonl"
    if not pred_path.is_file() or not frozen_path.is_file():
        raise FileNotFoundError("Completed VLM JSONL and frozen Pet predictions are required")
    records = [json.loads(x) for x in pred_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    good = [r for r in records if r.get("status") == "ok"]
    if len(good) != 200:
        raise RuntimeError(f"Expected the preserved 200 successful VLM rows, found {len(good)}")
    frozen = [json.loads(x) for x in frozen_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    # All generation is already complete and hashable. Only now read test labels.
    prediction_hash = sha(pred_path)
    truth = read_truth()
    sample_y = [int(truth.get((str(r["left_id"]), str(r["right_id"])), 0)) for r in good]
    sample_pred = [bool(r.get("pred", False)) for r in good]
    sample_metrics = metric(sample_pred, sample_y)
    latencies = [float(r.get("latency_ms", 0.0)) for r in good if float(r.get("latency_ms", 0.0)) > 0]
    review = estimate_end_to_end(frozen, good, truth, n_boot=2000)
    prompt_tokens = sum(int(r.get("prompt_tokens", r.get("in_tok", 0))) for r in good)
    completion_tokens = sum(int(r.get("completion_tokens", r.get("out_tok", 0))) for r in good)
    summary = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        backup = OUT / "pet_real_vlm_summary.pre_endpoint_fix.json"
        if not backup.exists():
            backup.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # Remove the superseded point estimate whose automatic-zone labels were
    # incorrectly copied from model decisions. The new names are denominator-
    # explicit and are the only endpoint estimates in the canonical summary.
    summary.pop("end_to_end_estimate", None)
    summary.update({
        "status": "completed_offline_recomputed",
        "real_vlm_called": True,
        "api_calls": len(good), "failed_calls": 0,
        "retries": sum(max(0, int(r.get("attempts", 1)) - 1) for r in good),
        "sample_count": len(good), "completed_count": len(good),
        "prediction_jsonl": str(pred_path.relative_to(ROOT)),
        "prediction_sha256": prediction_hash,
        "review_sample_metrics": {
            **sample_metrics,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "latency_ms_p50": float(np.quantile(latencies, .50)),
            "latency_ms_p95": float(np.quantile(latencies, .95)),
            "latency_ms_p99": float(np.quantile(latencies, .99)),
            "denominator_note": "200 completed Review candidates; classification metrics use only these sampled Review labels",
        },
        **review,
        "label_blind_enforced": True,
        "api_calls_added_by_recompute": 0,
    })
    # Retain historical flat metrics only as aliases to the Review sample.
    summary["metrics"] = sample_metrics
    summary["prompt_tokens"] = prompt_tokens
    summary["completion_tokens"] = completion_tokens
    summary["total_tokens"] = prompt_tokens + completion_tokens
    summary["latency_ms_p50"] = float(np.quantile(latencies, .50))
    summary["latency_ms_p95"] = float(np.quantile(latencies, .95))
    summary["latency_ms_p99"] = float(np.quantile(latencies, .99))
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("status", "prediction_sha256", "review_sample_metrics",
          "candidate_level_e2e_estimate", "full_dataset_e2e_estimate", "mock_oracle_upper_bound",
          "estimation_protocol")}, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
