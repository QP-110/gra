"""
统一多模态（文本 / 图片 / 视频）端到端评测脚本：
直接读取 prepare_multimodal_data.py 生成的标准目录（left.csv, right.csv, train_fit.csv, train_cal.csv, val_select.csv, test_blind.csv），
执行：冻结多模态编码 -> 困难负例残差校准 -> 自然分布 Platt 校准与风险受控双阈值 -> 5 组同条件消融（B0–B3 + Ours）。

用法示例：
  # 文本 PAWS（Mock 联调 / DeepSeek 正式运行）
  python3 experiments/run_multimodal_v2.py --modality text --data_dir data/paws_join --out_dir results_v2/paws --udf mock
  python3 experiments/run_multimodal_v2.py --modality text --data_dir data/paws_join --out_dir results_v2/paws_ds --udf deepseek

  # 图片 Oxford-IIIT Pet（CLIP 编码 + VLM 复核）
  python3 experiments/run_multimodal_v2.py --modality image --data_dir data/pet_join --out_dir results_v2/pet_vlm --udf vlm --vlm_model gpt-4o-mini

  # 视频 UCF-101（6 帧 CLIP 均值池化 + 2x2 故事板 VLM 复核）
  python3 experiments/run_multimodal_v2.py --modality video --data_dir data/ucf101_join --out_dir results_v2/ucf101_vlm --udf vlm --num_frames 6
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

from spatial_join_v2 import (
    encode_modality,
    train_calibrator,
    apply_calibrator,
    generate_candidates,
    build_pair_features,
    fit_calibrated_scorer,
    compute_ece,
    select_dual_thresholds,
    route_candidates,
    DeepSeekPairUDF,
    VisionPairUDF,
    MockPairUDF,
    evaluate_predictions,
    save_audit_json,
)


def _load_side(path: Path) -> tuple[list[str], list[str]]:
    ids, payloads = [], []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ids.append(row["id"].strip())
            payloads.append(row["payload"].strip())
    return ids, payloads


def _load_pos(path: Path) -> set[tuple[str, str]]:
    pos: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if str(row["label"]).strip() == "1":
                pos.add((row["left_id"].strip(), row["right_id"].strip()))
    return pos


def _load_split_members(path: Path) -> dict[str, dict[str, list[str]]]:
    members = json.loads(path.read_text(encoding="utf-8"))
    required = {"train_fit", "train_cal", "val_select", "test_blind"}
    if set(members) != required:
        raise ValueError(f"split_members.json must contain exactly {sorted(required)}")
    for split_name, split in members.items():
        if set(split) != {"left_ids", "right_ids"}:
            raise ValueError(f"Invalid member lists for {split_name}")
    return members


def _collect_variant(name, cands, ids_a, ids_b, items_a, items_b, probs, tau_l, tau_h):
    decisions = list(route_candidates(probs, tau_l, tau_h))
    cand_pairs = [(ids_a[c.left_idx], ids_b[c.right_idx]) for c in cands]

    auto_pred_pairs: set[tuple[str, str]] = set()
    review_items = []
    for c, pid, dec in zip(cands, cand_pairs, decisions):
        if dec == "accept":
            auto_pred_pairs.add(pid)
        elif dec == "review":
            review_items.append((pid[0], pid[1], items_a[c.left_idx], items_b[c.right_idx]))

    return {
        "name": name,
        "candidate_pairs": cand_pairs,
        "decisions": decisions,
        "auto_pred_pairs": auto_pred_pairs,
        "review_items": review_items,
        "review_pairs": {item[:2] for item in review_items},
        "tau_l": tau_l,
        "tau_h": tau_h,
    }


def _write_variant_predictions(collected, udf_res, udf_ledger, out_dir):
    pred_pairs = set(collected["auto_pred_pairs"])
    pred_pairs.update(pair for pair, matched in udf_res.items() if matched)
    cand_pairs = collected["candidate_pairs"]
    decisions = collected["decisions"]
    name = collected["name"]
    prediction_path = out_dir / f"predictions_{name}.jsonl"
    with prediction_path.open("w", encoding="utf-8", newline="\n") as stream:
        for pair, decision in zip(cand_pairs, decisions):
            stream.write(json.dumps({
                "left_id": pair[0],
                "right_id": pair[1],
                "route": decision,
                "predicted_match": pair in pred_pairs,
            }, ensure_ascii=False) + "\n")

    return {
        "candidate_pairs": cand_pairs,
        "decisions": decisions,
        "pred_pairs": pred_pairs,
        "tau_l": collected["tau_l"],
        "tau_h": collected["tau_h"],
        "review_count": len(collected["review_pairs"]),
        "udf_ledger": dict(udf_ledger),
        "prediction_sha256": hashlib.sha256(prediction_path.read_bytes()).hexdigest(),
    }


def _run_variant(name, cands, ids_a, ids_b, items_a, items_b, probs, tau_l, tau_h, udf, out_dir):
    collected = _collect_variant(name, cands, ids_a, ids_b, items_a, items_b, probs, tau_l, tau_h)
    udf_res = udf.verify_batch(collected["review_items"], out_dir / f"udf_responses_{name}.jsonl")
    return _write_variant_predictions(collected, udf_res, udf.stats, out_dir)


def _score_variant(result, truth_pairs):
    metrics = evaluate_predictions(
        result["candidate_pairs"],
        result["decisions"],
        result["pred_pairs"],
        truth_pairs,
    )
    metrics["tau_l"] = result["tau_l"]
    metrics["tau_h"] = result["tau_h"]
    metrics["udf_ledger"] = result["udf_ledger"]
    metrics["prediction_sha256"] = result["prediction_sha256"]
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Unified Multimodal Spatial Join v2 Runner")
    ap.add_argument("--modality", choices=["text", "image", "video"], required=True)
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--eval_split", choices=["val_select", "test_blind"], default="val_select")
    ap.add_argument("--encoder_model", type=str, default=None, help="留空则按模态使用默认冻结模型 (BGE/CLIP)")
    ap.add_argument("--num_frames", type=int, default=6, help="视频模态均匀抽帧数")
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--gap", type=float, default=1.2)
    ap.add_argument("--risk_alpha", type=float, default=0.02)
    ap.add_argument("--udf", choices=["mock", "deepseek", "vlm"], default="mock")
    ap.add_argument("--vlm_base_url", type=str, default="https://api.openai.com/v1")
    ap.add_argument("--vlm_model", type=str, default="gpt-4o-mini")
    ap.add_argument("--deepseek_model", type=str, default="deepseek-chat")
    ap.add_argument("--max_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.udf == "mock" and args.eval_split == "test_blind":
        raise RuntimeError("Audit violation: mock UDF is forbidden on test_blind. Use --eval_split val_select for offline debugging.")
    deepseek_api_key = os.environ.get("DEEPSEEK_API_KEY", "") if args.udf == "deepseek" else ""
    if args.udf == "deepseek" and not deepseek_api_key:
        raise RuntimeError("请先设置 DEEPSEEK_API_KEY")

    members = _load_split_members(args.data_dir / "split_members.json")
    ids_a, items_a = _load_side(args.data_dir / "left.csv")
    ids_b, items_b = _load_side(args.data_dir / "right.csv")
    id2idx_a = {v: i for i, v in enumerate(ids_a)}
    id2idx_b = {v: i for i, v in enumerate(ids_b)}
    for split_name, split_members in members.items():
        missing_a = set(split_members["left_ids"]) - id2idx_a.keys()
        missing_b = set(split_members["right_ids"]) - id2idx_b.keys()
        if missing_a or missing_b:
            raise ValueError(f"Unknown IDs in split_members.json for {split_name}")

    fit_pos = _load_pos(args.data_dir / "train_fit.csv")
    cal_pos = _load_pos(args.data_dir / "train_cal.csv")
    val_pos = _load_pos(args.data_dir / "val_select.csv")

    fit_pos_idx = {(id2idx_a[a], id2idx_b[b]) for a, b in fit_pos if a in id2idx_a and b in id2idx_b}

    # 1. 冻结多模态编码
    raw_a, hash_a = encode_modality(args.modality, items_a, model_name=args.encoder_model, num_frames=args.num_frames)
    raw_b, hash_b = encode_modality(args.modality, items_b, model_name=args.encoder_model, num_frames=args.num_frames)

    # 2. 困难负例残差校准（仅在 train_fit 上拟合，train_cal 仅用于早停监控）
    cal_left_ids = members["train_cal"]["left_ids"]
    cal_right_ids = members["train_cal"]["right_ids"]
    cal_left_global = [id2idx_a[item_id] for item_id in cal_left_ids]
    cal_right_global = [id2idx_b[item_id] for item_id in cal_right_ids]
    cal_left_lookup = {global_idx: local_idx for local_idx, global_idx in enumerate(cal_left_global)}
    cal_right_lookup = {global_idx: local_idx for local_idx, global_idx in enumerate(cal_right_global)}
    cal_pos_idx = {
        (cal_left_lookup[id2idx_a[left_id]], cal_right_lookup[id2idx_b[right_id]])
        for left_id, right_id in cal_pos
        if id2idx_a[left_id] in cal_left_lookup and id2idx_b[right_id] in cal_right_lookup
    }
    cal_model, cal_audit = train_calibrator(
        raw_a,
        raw_b,
        fit_pos_idx,
        monitor_emb_left=raw_a[cal_left_global],
        monitor_emb_right=raw_b[cal_right_global],
        monitor_pos_pairs=cal_pos_idx,
        seed=args.seed,
    )
    cal_a = apply_calibrator(cal_model, raw_a)
    cal_b = apply_calibrator(cal_model, raw_b)

    def sub_cands(l_idxs, r_idxs, top_k, use_cal):
        cands_local = generate_candidates(
            raw_a[l_idxs], raw_b[r_idxs], cal_a[l_idxs], cal_b[r_idxs],
            top_k=top_k, similarity_gap=args.gap, use_calibrated=use_cal,
        )
        # 映射回全局索引
        from spatial_join_v2.calibrator_v2 import CandidateRecord
        return [
            CandidateRecord(
                left_idx=l_idxs[c.left_idx],
                right_idx=r_idxs[c.right_idx],
                rank=c.rank,
                raw_cos=c.raw_cos,
                cal_cos=c.cal_cos,
                cal_margin_to_top1=c.cal_margin_to_top1,
            )
            for c in cands_local
        ]

    def build_split_dataset(split_name, pos_set, use_cal, use_calibrated_features=True):
        l_idxs = [id2idx_a[a] for a in members[split_name]["left_ids"]]
        r_idxs = [id2idx_b[b] for b in members[split_name]["right_ids"]]
        cands = sub_cands(l_idxs, r_idxs, args.top_k, use_cal=use_cal)
        X = build_pair_features(
            cands,
            items_a,
            items_b,
            modality=args.modality,
            use_calibrated_features=use_calibrated_features,
        )
        y = np.array([1 if (ids_a[c.left_idx], ids_b[c.right_idx]) in pos_set else 0 for c in cands], dtype=np.int32)
        return cands, X, y

    _, X_fit, y_fit = build_split_dataset("train_fit", fit_pos, use_cal=True)
    _, X_cal, y_cal = build_split_dataset("train_cal", cal_pos, use_cal=True)
    c_val_cal, X_val, y_val = build_split_dataset("val_select", val_pos, use_cal=True)

    _, X_fit_r, y_fit_r = build_split_dataset(
        "train_fit", fit_pos, use_cal=False, use_calibrated_features=False
    )
    _, X_cal_r, y_cal_r = build_split_dataset(
        "train_cal", cal_pos, use_cal=False, use_calibrated_features=False
    )
    c_val_raw, X_val_r, y_val_r = build_split_dataset(
        "val_select", val_pos, use_cal=False, use_calibrated_features=False
    )

    base_cal, prob_cal = fit_calibrated_scorer(X_fit, y_fit, X_cal, y_cal, seed=args.seed)
    base_raw, prob_raw = fit_calibrated_scorer(X_fit_r, y_fit_r, X_cal_r, y_cal_r, seed=args.seed)

    val_p_uncal = base_cal.predict_proba(X_val)[:, 1]
    val_p_cal = prob_cal.predict_proba(X_val)[:, 1]
    ece_before, bins_before = compute_ece(val_p_uncal, y_val)
    ece_after, bins_after = compute_ece(val_p_cal, y_val)

    tau_l_ours, tau_h_ours = select_dual_thresholds(val_p_cal, y_val, args.risk_alpha, args.risk_alpha)
    tau_l_uncal, tau_h_uncal = select_dual_thresholds(val_p_uncal, y_val, args.risk_alpha, args.risk_alpha)
    tau_l_raw, tau_h_raw = select_dual_thresholds(prob_raw.predict_proba(X_val_r)[:, 1], y_val_r, args.risk_alpha, args.risk_alpha)

    def make_udf():
        if args.udf == "deepseek":
            return DeepSeekPairUDF(api_key=deepseek_api_key, model=args.deepseek_model, max_workers=args.max_workers, max_retries=3)
        if args.udf == "vlm":
            key = os.environ.get("VLM_API_KEY") or os.environ.get("OPENAI_API_KEY", "")
            if not key:
                raise RuntimeError("请先设置 VLM_API_KEY 或 OPENAI_API_KEY")
            return VisionPairUDF(
                api_key=key,
                base_url=args.vlm_base_url,
                model=args.vlm_model,
                modality=args.modality,
                max_workers=args.max_workers,
            )
        return MockPairUDF(truth_pairs=val_pos, seed=args.seed)

    eval_members = members[args.eval_split]
    eval_l_idx = [id2idx_a[a] for a in eval_members["left_ids"]]
    eval_r_idx = [id2idx_b[b] for b in eval_members["right_ids"]]
    c_eval_cal, X_eval_cal, _ = build_split_dataset(args.eval_split, set(), use_cal=True)
    c_eval_raw, X_eval_raw, _ = build_split_dataset(
        args.eval_split, set(), use_cal=False, use_calibrated_features=False
    )
    p_eval_cal = prob_cal.predict_proba(X_eval_cal)[:, 1]
    p_eval_uncal = base_cal.predict_proba(X_eval_cal)[:, 1]
    p_eval_raw = prob_raw.predict_proba(X_eval_raw)[:, 1]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    variant_specs = {
        "B0_raw_all_llm": (c_eval_raw, p_eval_raw, -0.01, 1.01),
        "B1_raw_calibrated_route": (c_eval_raw, p_eval_raw, tau_l_raw, tau_h_raw),
        "B2_cal_uncalibrated_route": (c_eval_cal, p_eval_uncal, tau_l_uncal, tau_h_uncal),
        "B3_cal_no_llm": (c_eval_cal, p_eval_cal, 0.5, 0.5),
        "Ours_full": (c_eval_cal, p_eval_cal, tau_l_ours, tau_h_ours),
    }
    collected_variants = {}
    for name, (cands, probs, tau_l, tau_h) in variant_specs.items():
        collected_variants[name] = _collect_variant(name, cands, ids_a, ids_b, items_a, items_b, probs, tau_l, tau_h)

    inference_results = {}
    shared_udf_audit = None
    if args.eval_split == "test_blind" and args.udf == "deepseek":
        union_items_by_pair = {}
        for collected in collected_variants.values():
            for item in collected["review_items"]:
                union_items_by_pair.setdefault(item[:2], item)
        union_path = args.out_dir / "deepseek_union_predictions.jsonl"
        union_udf = DeepSeekPairUDF(
            api_key=deepseek_api_key,
            model=args.deepseek_model,
            max_workers=args.max_workers,
            max_retries=3,
        )
        union_predictions = union_udf.verify_batch(list(union_items_by_pair.values()), union_path)
        union_records = {}
        with union_path.open("r", encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                union_records[(record["left_id"], record["right_id"])] = record
        union_hash = hashlib.sha256(union_path.read_bytes()).hexdigest()
        union_wall_clock = union_udf.stats["wall_clock_s"]

        for name, collected in collected_variants.items():
            relevant_records = [union_records[pair] for pair in collected["review_pairs"]]
            latencies = sorted(record["latency_ms"] for record in relevant_records if record["latency_ms"] > 0)
            ledger = {
                "logical_reviews": len(collected["review_pairs"]),
                "api_calls": len(collected["review_pairs"]),
                "api_requests": sum(record["attempts"] for record in relevant_records),
                "retries": sum(max(0, record["attempts"] - 1) for record in relevant_records),
                "failed_calls": sum(record["status"] != "ok" for record in relevant_records),
                "input_tokens": sum(record["in_tok"] for record in relevant_records),
                "output_tokens": sum(record["out_tok"] for record in relevant_records),
                "shared_union_wall_clock_s": union_wall_clock,
                "latency_ms_median": round(latencies[len(latencies) // 2], 2) if latencies else 0.0,
                "latency_ms_p95": round(latencies[int(0.95 * (len(latencies) - 1))], 2) if latencies else 0.0,
            }
            variant_results = {
                pair: union_predictions[pair]
                for pair in collected["review_pairs"]
            }
            inference_results[name] = _write_variant_predictions(
                collected, variant_results, ledger, args.out_dir
            )

        shared_udf_audit = {
            "unique_pairs_requested": union_udf.stats["api_calls"],
            "api_requests": sum(record["attempts"] for record in union_records.values()),
            "retries": union_udf.stats["retries"],
            "failed_calls": union_udf.stats["failed_calls"],
            "input_tokens": union_udf.stats["input_tokens"],
            "output_tokens": union_udf.stats["output_tokens"],
            "wall_clock_s": union_wall_clock,
            "latency_ms_median": union_udf.stats["latency_ms_median"],
            "latency_ms_p95": union_udf.stats["latency_ms_p95"],
            "predictions_sha256": union_hash,
        }
    else:
        for name, collected in collected_variants.items():
            udf = make_udf()
            udf_results = udf.verify_batch(
                collected["review_items"], args.out_dir / f"udf_responses_{name}.jsonl"
            )
            inference_results[name] = _write_variant_predictions(
                collected, udf_results, udf.stats, args.out_dir
            )

    prediction_hashes = {name: result["prediction_sha256"] for name, result in inference_results.items()}
    if args.eval_split == "test_blind":
        eval_pos = _load_pos(args.data_dir / "test_blind.csv")
    else:
        eval_pos = val_pos

    topk_curve = {"raw": {}, "calibrated": {}}
    eval_positive_count = len(eval_pos)
    for k in [1, 3, 5, 10, 20]:
        c_raw = sub_cands(eval_l_idx, eval_r_idx, k, use_cal=False)
        c_cal = sub_cands(eval_l_idx, eval_r_idx, k, use_cal=True)
        topk_curve["raw"][str(k)] = round(len({(ids_a[c.left_idx], ids_b[c.right_idx]) for c in c_raw} & eval_pos) / max(1, eval_positive_count), 4)
        topk_curve["calibrated"][str(k)] = round(len({(ids_a[c.left_idx], ids_b[c.right_idx]) for c in c_cal} & eval_pos) / max(1, eval_positive_count), 4)

    variants = {name: _score_variant(result, eval_pos) for name, result in inference_results.items()}
    baseline_tokens = (
        variants["B0_raw_all_llm"]["udf_ledger"].get("input_tokens", 0)
        + variants["B0_raw_all_llm"]["udf_ledger"].get("output_tokens", 0)
    )
    for name, result in inference_results.items():
        ledger = variants[name]["udf_ledger"]
        total_tokens = ledger.get("input_tokens", 0) + ledger.get("output_tokens", 0)
        variants[name]["review_count"] = result["review_count"]
        variants[name]["total_tokens"] = total_tokens
        variants[name]["token_savings_rate_vs_B0"] = (
            round(1.0 - total_tokens / baseline_tokens, 6) if baseline_tokens else 0.0
        )

    summary = {
        "protocol": {
            "modality": args.modality,
            "data_dir": str(args.data_dir),
            "encoder_model": args.encoder_model or ("BAAI/bge-small-en-v1.5" if args.modality == "text" else "openai/clip-vit-base-patch32"),
            "emb_hash_left": hash_a,
            "emb_hash_right": hash_b,
            "top_k": args.top_k,
            "gap": args.gap,
            "risk_alpha": args.risk_alpha,
            "udf_mode": args.udf,
            "eval_split": args.eval_split,
            "label_blind_enforced": True,
            "prediction_sha256": prediction_hashes,
            "seed": args.seed,
        },
        "calibrator_audit": cal_audit,
        "topk_candidate_recall": topk_curve,
        "calibration_diagnostics": {
            "val_ece_before": ece_before,
            "val_ece_after": ece_after,
            "bins_before": bins_before,
            "bins_after": bins_after,
        },
        "shared_udf_audit": shared_udf_audit,
        "variants": variants,
    }
    save_audit_json(summary, args.out_dir / "summary_v2.json")
    print(f"[OK] Saved multimodal audit summary to {args.out_dir / 'summary_v2.json'}")
    for k, v in variants.items():
        print(f"  {k:28s} | F1={v['f1']:.4f} | P={v['precision']:.4f} | R={v['recall']:.4f} | API={v['udf_ledger']['api_calls']:5d} | ReviewRate={v['review_rate']:.3f}")


if __name__ == "__main__":
    main()
