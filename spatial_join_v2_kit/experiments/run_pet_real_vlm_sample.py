"""Pet VLM review sample with DeepSeek Thinking disabled and blind scoring."""
from __future__ import annotations
import base64, csv, hashlib, json, os, random, re, time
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


def estimate_end_to_end(frozen_rows, sampled_records, truth, measured_accuracy):
    sampled = {(r["left_id"], r["right_id"]): bool(r.get("pred", False)) for r in sampled_records}
    auto_rows, review_all, fixed_preds, labels = [], [], [], []
    for d in frozen_rows:
        lid = str(d["left_id"])
        for c in d.get("scored_candidates", []):
            rid = str(c["right_id"])
            y = truth.get((lid, rid), 0)
            decision = c.get("decisions", {}).get("0.05", {}).get("calibrated_platt", "review")
            if decision == "accept":
                fixed_preds.append(True)
            elif decision == "reject":
                fixed_preds.append(False)
            else:
                review_all.append((lid, rid, y))
    oracle_preds = [y for _, _, y in review_all] + fixed_preds
    oracle_labels = [y for _, _, y in review_all] + fixed_preds
    oracle = metric(oracle_preds, oracle_labels)
    observed = []
    unobserved = []
    for pair in review_all:
        if pair[:2] in sampled:
            observed.append((sampled[pair[:2]], pair[2]))
        else:
            unobserved.append(pair[2])
    rng = np.random.default_rng(SEED)
    draws = []
    p = min(1.0, max(0.0, float(measured_accuracy)))
    for _ in range(1000):
        preds = list(fixed_preds) + [pred for pred, _ in observed]
        ys = list(fixed_preds) + [y for _, y in observed]
        if unobserved:
            ys.extend(unobserved)
            sampled_correct = rng.random(len(unobserved)) < p
            preds.extend([y if ok else 1 - y for y, ok in zip(unobserved, sampled_correct)])
        draws.append(metric(preds, ys)["f1"])
    return {"estimated_f1_mean": float(np.mean(draws)), "estimated_f1_p025": float(np.quantile(draws, .025)), "estimated_f1_p975": float(np.quantile(draws, .975)), "review_total": len(review_all), "review_observed": len(observed), "method": "unsampled Review correctness Bernoulli sampled from measured Review accuracy", "mock_oracle_upper_bound": oracle}


def main():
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
    endpoint = estimate_end_to_end(frozen_rows, records, truth, review_metrics["accuracy"])
    prompt_tokens = sum(r.get("prompt_tokens", r.get("in_tok", 0)) for r in records)
    completion_tokens = sum(r.get("completion_tokens", r.get("out_tok", 0)) for r in records)
    summary.update({"status": "completed_with_failures" if failed else "completed", "real_vlm_called": True, "sample_count": len(records), "completed_count": len(records), "prediction_sha256": prediction_sha256, "metrics": review_metrics, "end_to_end_estimate": endpoint, "api_calls": api_calls, "failed_calls": failed, "retries": retries, "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens, "wall_clock_s": time.perf_counter() - started, "latency_ms_p50": float(np.percentile(latencies, 50)) if latencies else 0.0, "latency_ms_p95": float(np.percentile(latencies, 95)) if latencies else 0.0, "latency_ms_p99": float(np.percentile(latencies, 99)) if latencies else 0.0, "estimated_cost_usd": None, "cost_note": "未提供模型计费单价，保留真实 token 账本。"})
    (OUT / "pet_real_vlm_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__": main()
