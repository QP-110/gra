"""
独立绘图脚本：只读取冻结的 summary_v2.json 生成 3 张核心论文配图，不重新训练模型。
用法：
  python3 experiments/plot_v2_results.py --summary results_v2/dblp_acm/summary_v2.json --out_dir results_v2/dblp_acm/figures
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()

    data = json.loads(args.summary.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 图 A: 小预算 Top-k 候选召回对比
    ks = sorted(int(k) for k in data["topk_candidate_recall"]["raw"].keys())
    r_raw = [data["topk_candidate_recall"]["raw"][str(k)] for k in ks]
    r_cal = [data["topk_candidate_recall"]["calibrated"][str(k)] for k in ks]

    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=220)
    ax.plot(ks, r_raw, marker="o", lw=2.0, color="#c0392b", label="Frozen embedding (Raw cosine)")
    ax.plot(ks, r_cal, marker="s", lw=2.2, color="#2471a3", label="Residual calibrated (Hard-Neg InfoNCE)")
    for k, y1, y2 in zip(ks, r_raw, r_cal):
        ax.text(k, y2 + 0.015, f"{y2:.3f}", ha="center", va="bottom", fontsize=8.5, color="#2471a3")
    ax.set_xlabel("Top-k candidate budget per left record")
    ax.set_ylabel("Candidate recall")
    ax.set_title("Candidate Recall at Small Top-k Budgets")
    ax.set_xticks(ks)
    ax.set_ylim(0.0, 1.08)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(args.out_dir / "fig_v2_topk_recall.png", dpi=220)
    plt.close(fig)

    # 图 B: 概率校准可靠性对比（Calibration Reliability Diagram）
    diag = data["calibration_diagnostics"]
    fig, ax = plt.subplots(figsize=(5.8, 4.4), dpi=220)
    ax.plot([0, 1], [0, 1], "--", color="#666666", lw=1.2, label="Perfect calibration")
    if diag["bins_before"]:
        bx = [b["avg_conf"] for b in diag["bins_before"]]
        by = [b["avg_acc"] for b in diag["bins_before"]]
        ax.plot(bx, by, "o-", color="#d35400", lw=1.8, label=f"Uncalibrated (ECE={diag['val_ece_before']:.4f})")
    if diag["bins_after"]:
        ax_x = [b["avg_conf"] for b in diag["bins_after"]]
        ax_y = [b["avg_acc"] for b in diag["bins_after"]]
        ax.plot(ax_x, ax_y, "s-", color="#1e8449", lw=2.0, label=f"Platt calibrated (ECE={diag['val_ece_after']:.4f})")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Empirical positive fraction")
    ax.set_title("Probability Calibration Reliability Diagram")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    fig.savefig(args.out_dir / "fig_v2_calibration_reliability.png", dpi=220)
    plt.close(fig)

    # 图 C: 真实 LLM 调用成本 vs 端到端 F1 对比
    variants = data["variants"]
    labels_map = {
        "B0_raw_all_llm": "B0: Raw + All LLM",
        "B1_raw_calibrated_route": "B1: Raw + CalRoute",
        "B2_cal_uncalibrated_route": "B2: Cal + UncalRoute",
        "B3_cal_no_llm": "B3: Cal + No LLM",
        "Ours_full": "Ours (Full)",
    }
    colors = ["#7f8c8d", "#e67e22", "#9b59b6", "#2ecc71", "#2471a3"]
    label_offsets = {
        "B0_raw_all_llm": (-10, 10),
        "B1_raw_calibrated_route": (-10, 11),
        "B2_cal_uncalibrated_route": (9, -12),
        "B3_cal_no_llm": (7, 7),
        "Ours_full": (10, -13),
    }
    fig, ax = plt.subplots(figsize=(6.6, 4.2), dpi=220)
    for (k, v), col in zip(variants.items(), colors):
        calls = v["udf_ledger"]["api_calls"]
        f1 = v["f1"]
        ms = 130 if k == "Ours_full" else 75
        marker = "*" if k == "Ours_full" else "o"
        ax.scatter([calls], [f1], s=ms, color=col, marker=marker, zorder=4, label=labels_map.get(k, k))
        offset = label_offsets.get(k, (6, 5))
        ax.annotate(
            f"{f1:.3f}",
            (calls, f1),
            textcoords="offset points",
            xytext=offset,
            fontsize=8.5,
            color=col,
            ha="right" if offset[0] < 0 else "left",
        )
    ax.set_xlabel("Actual LLM Pair-UDF API Calls")
    ax.set_ylabel("End-to-End F1")
    ax.set_title("Quality vs. Measured LLM Verification Calls")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    plt.tight_layout()
    fig.savefig(args.out_dir / "fig_v2_cost_quality_pareto.png", dpi=220)
    plt.close(fig)
    print(f"Generated 3 figures in {args.out_dir}")


if __name__ == "__main__":
    main()
