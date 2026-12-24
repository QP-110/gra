"""
Spatial Join v2 端到端实验与 5 组基线消融脚本（早期调试/遗留入口）。
本脚本读取 tableA/tableB/test.csv，不用于生成论文 v2 test_blind 盲测结果。
论文正式文本盲测入口为 experiments/run_multimodal_v2.py，该入口在完成五变体预测
及 SHA-256 落盘后才读取 test_blind.csv。Pet 冻结确认入口为
experiments/confirm_pet_blind.py。

用法示例：
  # 1. 本地使用 DeepMatcher 格式数据集 + Mock UDF 快速联调
  python3 experiments/run_e2e_v2.py --data_dir data/dblp_acm --out_dir results_v2/dblp_acm --udf mock

  # 2. 本示例仅供遗留数据格式联调，不是论文正式盲测运行方式
  export DEEPSEEK_API_KEY="sk-..."
  python3 experiments/run_e2e_v2.py --data_dir data/dblp_acm --out_dir results_v2/dblp_acm --udf deepseek --top_k 10
"""
from __future__ import annotations
import argparse
import csv
import os
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spatial_join_v2 import (
    encode_frozen,
    train_calibrator,
    apply_calibrator,
    generate_candidates,
    build_pair_features,
    fit_calibrated_scorer,
    compute_ece,
    select_dual_thresholds,
    route_candidates,
    DeepSeekPairUDF,
    MockPairUDF,
    evaluate_predictions,
    save_audit_json,
)


def load_table_csv(path: Path) -> tuple[list[str], list[str]]:
    """读取 DeepMatcher 格式 tableA.csv / tableB.csv，将所有非 id 列拼接为文本。"""
    ids, texts = [], []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = str(row["id"]).strip()
            parts = [f"{k}: {v.strip()}" for k, v in row.items() if k != "id" and v and v.strip()]
            ids.append(rid)
            texts.append(" | ".join(parts))
    return ids, texts


def load_positive_pairs_csv(path: Path) -> set[tuple[str, str]]:
    """读取 train.csv / valid.csv / test.csv 中的正例对 (ltable_id, rtable_id)。"""
    pos: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if str(row["label"]).strip() == "1":
                pos.add((str(row["ltable_id"]).strip(), str(row["rtable_id"]).strip()))
    return pos


def run_one_variant(
    name: str,
    cands,
    ids_a: list[str],
    ids_b: list[str],
    texts_a: list[str],
    texts_b: list[str],
    probs: np.ndarray,
    tau_l: float,
    tau_h: float,
    udf,
    truth_test: set[tuple[str, str]],
    out_dir: Path,
) -> dict:
    decisions = list(route_candidates(probs, tau_l, tau_h))
    cand_pairs = [(ids_a[c.left_idx], ids_b[c.right_idx]) for c in cands]

    pred_pairs: set[tuple[str, str]] = set()
    review_items: list[tuple[str, str, str, str]] = []
    for c, p_id, dec in zip(cands, cand_pairs, decisions):
        if dec == "accept":
            pred_pairs.add(p_id)
        elif dec == "review":
            review_items.append((p_id[0], p_id[1], texts_a[c.left_idx], texts_b[c.right_idx]))

    # 标签盲执行：先将复核预测全部落盘并算哈希
    udf_results = udf.verify_batch(review_items, out_dir / f"predictions_{name}.jsonl")
    for pair_id, is_match in udf_results.items():
        if is_match:
            pred_pairs.add(pair_id)

    # 落盘之后再对比 truth_test 计分
    metrics = evaluate_predictions(cand_pairs, decisions, pred_pairs, truth_test)
    metrics["tau_l"] = tau_l
    metrics["tau_h"] = tau_h
    metrics["udf_ledger"] = dict(udf.stats)
    return metrics


def main():
    ap = argparse.ArgumentParser(description="Spatial Join v2 End-to-End Evaluation")
    ap.add_argument("--data_dir", type=Path, required=True, help="包含 tableA.csv, tableB.csv, train.csv, valid.csv, test.csv 的目录")
    ap.add_argument("--out_dir", type=Path, default=Path("results_v2/run"))
    ap.add_argument("--model_name", type=str, default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--top_k", type=int, default=10)
    ap.add_argument("--gap", type=float, default=1.2)
    ap.add_argument("--risk_alpha", type=float, default=0.02, help="自动接受/拒绝区容忍误差上限")
    ap.add_argument("--udf", choices=["mock", "deepseek"], default="mock")
    ap.add_argument("--deepseek_model", type=str, default="deepseek-chat")
    ap.add_argument("--max_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ids_a, texts_a = load_table_csv(args.data_dir / "tableA.csv")
    ids_b, texts_b = load_table_csv(args.data_dir / "tableB.csv")
    id2idx_a = {v: i for i, v in enumerate(ids_a)}
    id2idx_b = {v: i for i, v in enumerate(ids_b)}

    train_pos_ids = load_positive_pairs_csv(args.data_dir / "train.csv")
    valid_pos_ids = load_positive_pairs_csv(args.data_dir / "valid.csv")
    test_pos_ids = load_positive_pairs_csv(args.data_dir / "test.csv")

    # 将 train 正例按 80/20 划出 train_fit 与 train_cal（自然分布校准集）
    rng = np.random.default_rng(args.seed)
    train_list = sorted(train_pos_ids)
    perm = rng.permutation(len(train_list))
    n_fit = int(0.8 * len(train_list))
    fit_pos_ids = {train_list[i] for i in perm[:n_fit]}
    cal_pos_ids = {train_list[i] for i in perm[n_fit:]}

    fit_pos_idx = {(id2idx_a[a], id2idx_b[b]) for a, b in fit_pos_ids if a in id2idx_a and b in id2idx_b}

    # 1. 冻结句向量编码
    raw_a, hash_a = encode_frozen(texts_a, model_name=args.model_name)
    raw_b, hash_b = encode_frozen(texts_b, model_name=args.model_name)

    # 2. 仅在 train_fit 上训练困难负例残差校准器
    cal_model, cal_audit = train_calibrator(raw_a, raw_b, fit_pos_idx, seed=args.seed)
    cal_a = apply_calibrator(cal_model, raw_a)
    cal_b = apply_calibrator(cal_model, raw_b)

    # 3. 扫一遍小预算 Top-k 候选召回曲线（图 A 数据）
    topk_curve = {"raw": {}, "calibrated": {}}
    for k in [1, 3, 5, 10, 20]:
        c_raw = generate_candidates(raw_a, raw_b, cal_a, cal_b, top_k=k, similarity_gap=args.gap, use_calibrated=False)
        c_cal = generate_candidates(raw_a, raw_b, cal_a, cal_b, top_k=k, similarity_gap=args.gap, use_calibrated=True)
        raw_hits = len({(ids_a[c.left_idx], ids_b[c.right_idx]) for c in c_raw} & test_pos_ids)
        cal_hits = len({(ids_a[c.left_idx], ids_b[c.right_idx]) for c in c_cal} & test_pos_ids)
        topk_curve["raw"][str(k)] = round(raw_hits / max(1, len(test_pos_ids)), 4)
        topk_curve["calibrated"][str(k)] = round(cal_hits / max(1, len(test_pos_ids)), 4)

    # 4. 在固定预算 (top_k, gap) 下构造候选集合，拟合打分器与独立概率校准器
    cands_cal = generate_candidates(raw_a, raw_b, cal_a, cal_b, top_k=args.top_k, similarity_gap=args.gap, use_calibrated=True)
    cands_raw = generate_candidates(raw_a, raw_b, cal_a, cal_b, top_k=args.top_k, similarity_gap=args.gap, use_calibrated=False)

    X_cal_all = build_pair_features(cands_cal, texts_a, texts_b)
    X_raw_all = build_pair_features(cands_raw, texts_a, texts_b)

    # 为避免测试泄漏，仅用属于 train_fit / train_cal / valid 涉及的左对象构造对应子集
    fit_lefts = {a for a, _ in fit_pos_ids}
    cal_lefts = {a for a, _ in cal_pos_ids}
    val_lefts = {a for a, _ in valid_pos_ids}
    test_lefts = {a for a, _ in test_pos_ids}

    def slice_by_lefts(cands, X, allowed_lefts, pos_set):
        idx = [i for i, c in enumerate(cands) if ids_a[c.left_idx] in allowed_lefts]
        c_sub = [cands[i] for i in idx]
        X_sub = X[idx]
        y_sub = np.array([1 if (ids_a[c.left_idx], ids_b[c.right_idx]) in pos_set else 0 for c in c_sub], dtype=np.int32)
        return c_sub, X_sub, y_sub

    _, X_fit, y_fit = slice_by_lefts(cands_cal, X_cal_all, fit_lefts, fit_pos_ids)
    _, X_cal, y_cal = slice_by_lefts(cands_cal, X_cal_all, cal_lefts, cal_pos_ids)
    _, X_val, y_val = slice_by_lefts(cands_cal, X_cal_all, val_lefts, valid_pos_ids)
    c_test_cal, X_test_cal, _ = slice_by_lefts(cands_cal, X_cal_all, test_lefts, test_pos_ids)

    _, X_fit_r, y_fit_r = slice_by_lefts(cands_raw, X_raw_all, fit_lefts, fit_pos_ids)
    _, X_cal_r, y_cal_r = slice_by_lefts(cands_raw, X_raw_all, cal_lefts, cal_pos_ids)
    _, X_val_r, y_val_r = slice_by_lefts(cands_raw, X_raw_all, val_lefts, valid_pos_ids)
    c_test_raw, X_test_raw, _ = slice_by_lefts(cands_raw, X_raw_all, test_lefts, test_pos_ids)

    base_cal, prob_cal = fit_calibrated_scorer(X_fit, y_fit, X_cal, y_cal, seed=args.seed)
    base_raw, prob_raw = fit_calibrated_scorer(X_fit_r, y_fit_r, X_cal_r, y_cal_r, seed=args.seed)

    # 在验证集上诊断校准前后 ECE，并选择双阈值
    val_p_uncal = base_cal.predict_proba(X_val)[:, 1]
    val_p_cal = prob_cal.predict_proba(X_val)[:, 1]
    ece_before, bins_before = compute_ece(val_p_uncal, y_val)
    ece_after, bins_after = compute_ece(val_p_cal, y_val)

    tau_l_ours, tau_h_ours = select_dual_thresholds(val_p_cal, y_val, args.risk_alpha, args.risk_alpha)
    tau_l_uncal, tau_h_uncal = select_dual_thresholds(val_p_uncal, y_val, args.risk_alpha, args.risk_alpha)
    tau_l_raw, tau_h_raw = select_dual_thresholds(prob_raw.predict_proba(X_val_r)[:, 1], y_val_r, args.risk_alpha, args.risk_alpha)

    def make_udf():
        if args.udf == "deepseek":
            api_key = os.environ.get("DEEPSEEK_API_KEY", "")
            if not api_key:
                raise RuntimeError("请先设置环境变量 DEEPSEEK_API_KEY")
            return DeepSeekPairUDF(api_key=api_key, model=args.deepseek_model, max_workers=args.max_workers)
        return MockPairUDF(truth_pairs=test_pos_ids, seed=args.seed)

    # 5. 运行 5 组同条件对照（B0, B1, B2, B3, Ours）
    p_test_cal = prob_cal.predict_proba(X_test_cal)[:, 1]
    p_test_uncal = base_cal.predict_proba(X_test_cal)[:, 1]
    p_test_raw = prob_raw.predict_proba(X_test_raw)[:, 1]

    variants = {
        "B0_raw_all_llm": run_one_variant("B0_raw_all_llm", c_test_raw, ids_a, ids_b, texts_a, texts_b, p_test_raw, -0.01, 1.01, make_udf(), test_pos_ids, args.out_dir),
        "B1_raw_calibrated_route": run_one_variant("B1_raw_calibrated_route", c_test_raw, ids_a, ids_b, texts_a, texts_b, p_test_raw, tau_l_raw, tau_h_raw, make_udf(), test_pos_ids, args.out_dir),
        "B2_cal_uncalibrated_route": run_one_variant("B2_cal_uncalibrated_route", c_test_cal, ids_a, ids_b, texts_a, texts_b, p_test_uncal, tau_l_uncal, tau_h_uncal, make_udf(), test_pos_ids, args.out_dir),
        "B3_cal_no_llm": run_one_variant("B3_cal_no_llm", c_test_cal, ids_a, ids_b, texts_a, texts_b, p_test_cal, 0.5, 0.5, make_udf(), test_pos_ids, args.out_dir),
        "Ours_full": run_one_variant("Ours_full", c_test_cal, ids_a, ids_b, texts_a, texts_b, p_test_cal, tau_l_ours, tau_h_ours, make_udf(), test_pos_ids, args.out_dir),
    }

    summary = {
        "protocol": {
            "data_dir": str(args.data_dir),
            "model_name": args.model_name,
            "emb_hash_left": hash_a,
            "emb_hash_right": hash_b,
            "top_k": args.top_k,
            "gap": args.gap,
            "risk_alpha": args.risk_alpha,
            "udf_mode": args.udf,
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
        "variants": variants,
    }
    save_audit_json(summary, args.out_dir / "summary_v2.json")
    print(f"Done! Saved audit summary to {args.out_dir / 'summary_v2.json'}")
    for k, v in variants.items():
        print(f"  {k:28s} | F1={v['f1']:.4f} | P={v['precision']:.4f} | R={v['recall']:.4f} | API={v['udf_ledger']['api_calls']:5d} | ReviewRate={v['review_rate']:.3f}")


if __name__ == "__main__":
    main()
