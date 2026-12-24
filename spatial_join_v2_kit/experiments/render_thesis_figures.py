"""Render thesis figures from already-frozen JSON artifacts.

This script never trains a model and never changes any result JSON.  It is used
for layout-only fixes to figures whose source values are already recorded in
the v2 result directories.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


def render_ablation(summary_path: Path, output_path: Path) -> None:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    aggregates = data["aggregates"]
    top_k = data["protocol"]["top_k"]
    styles = {
        "raw_clip": ("Raw CLIP", "#7f8c8d", "o"),
        "naive_adapter_old": ("Naive Adapter (old)", "#c0392b", "x"),
        "calibrated_wo_anchor_reg": ("Calibrated w/o Anchor", "#e67e22", "s"),
        "calibrated_full": ("Calibrated Full", "#2471a3", "D"),
    }
    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=220)
    x = np.arange(len(top_k))
    for name, (label, color, marker) in styles.items():
        mean = np.array([aggregates[name]["mean"][str(k)] for k in top_k])
        std = np.array([aggregates[name]["sample_std"][str(k)] for k in top_k])
        ax.errorbar(x, mean, yerr=std, marker=marker, lw=1.9, capsize=3,
                    label=label, color=color)
    ax.set_xlabel("Top-k candidate budget")
    ax.set_ylabel("val_select Candidate Recall")
    ax.set_title("Oxford-IIIT Pet 5-Seed Calibrator Ablation")
    ax.set_xticks(x, [str(k) for k in top_k])
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220)
    plt.close(fig)


def render_pipeline(output_path: Path) -> None:
    labels = [
        "Input objects",
        "Frozen BGE / CLIP\nencoder",
        "Residual space\ncalibration",
        "Top-k / gap\ncandidate generation",
        "GBDT + natural-distribution\nPlatt dual-threshold routing",
    ]
    fig, ax = plt.subplots(figsize=(14.0, 5.8), dpi=220)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis("off")
    ax.set_title("v2 Auditable Spatial-Calibration Join Pipeline", fontsize=20, pad=18)
    xs = [0.3, 3.0, 5.7, 8.4, 11.1]
    y = 3.25
    width, height = 2.25, 1.15
    for x, label in zip(xs, labels):
        box = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.03,rounding_size=0.04",
                             linewidth=1.8, edgecolor="#1f4e79", facecolor="#eaf2f8")
        ax.add_patch(box)
        ax.text(x + width / 2, y + height / 2, label, ha="center", va="center", fontsize=11)
    for x in xs[:-1]:
        ax.add_patch(FancyArrowPatch((x + width, y + height / 2),
                                     (x + 2.7, y + height / 2),
                                     arrowstyle="-|>", mutation_scale=15,
                                     linewidth=1.5, color="#555555"))

    reject = FancyBboxPatch((8.4, 1.0), width, height, boxstyle="round,pad=0.03,rounding_size=0.04",
                            linewidth=1.8, edgecolor="#1f4e79", facecolor="#eaf2f8")
    review = FancyBboxPatch((11.1, 1.0), width, height, boxstyle="round,pad=0.03,rounding_size=0.04",
                            linewidth=1.8, edgecolor="#1f4e79", facecolor="#eaf2f8")
    ax.add_patch(reject)
    ax.add_patch(review)
    ax.text(9.525, 1.575, "Automatic accept / reject", ha="center", va="center", fontsize=11)
    ax.text(12.225, 1.575, "Pair-UDF review\n+ audit log", ha="center", va="center", fontsize=11)
    ax.add_patch(FancyArrowPatch((12.225, y), (9.525, 2.15), connectionstyle="arc3,rad=0.15",
                                 arrowstyle="-|>", mutation_scale=15, linewidth=1.5, color="#555555"))
    ax.add_patch(FancyArrowPatch((12.225, y), (12.225, 2.15),
                                 arrowstyle="-|>", mutation_scale=15, linewidth=1.5, color="#555555"))
    ax.text(10.55, 2.78, "route by calibrated risk", ha="center", va="center", fontsize=10, color="#555555")
    ax.text(12.55, 2.45, "review", ha="left", va="center", fontsize=10, color="#555555")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ablation-summary", type=Path, required=True)
    parser.add_argument("--ablation-output", type=Path, required=True)
    parser.add_argument("--pipeline-output", type=Path, required=True)
    args = parser.parse_args()
    render_ablation(args.ablation_summary, args.ablation_output)
    render_pipeline(args.pipeline_output)
    print(f"[OK] Saved {args.ablation_output}")
    print(f"[OK] Saved {args.pipeline_output}")


if __name__ == "__main__":
    main()
