"""Five-seed local ablation for Oxford-IIIT Pet val_select.

Only left/right.csv, train_fit.csv, train_cal.csv, val_select.csv, and
split_members.json are used. No UDF is constructed and test_blind.csv is never
opened.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spatial_join_v2 import (  # noqa: E402
    apply_calibrator,
    encode_modality,
    generate_candidates,
    train_calibrator,
)


SEEDS = [11, 29, 47, 83, 101]
TOP_KS = [1, 3, 5, 10, 20]


def load_side(path: Path) -> tuple[list[str], list[str]]:
    ids, payloads = [], []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            ids.append(row["id"].strip())
            payloads.append(row["payload"].strip())
    return ids, payloads


def load_pos(path: Path) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["label"].strip() == "1":
                pairs.add((row["left_id"].strip(), row["right_id"].strip()))
    return pairs


def candidate_recall(
    raw_a: np.ndarray,
    raw_b: np.ndarray,
    cal_a: np.ndarray,
    cal_b: np.ndarray,
    left_indices: list[int],
    right_indices: list[int],
    ids_a: list[str],
    ids_b: list[str],
    positives: set[tuple[str, str]],
    top_k: int,
    use_calibrated: bool,
) -> float:
    candidates = generate_candidates(
        raw_a[left_indices],
        raw_b[right_indices],
        cal_a[left_indices],
        cal_b[right_indices],
        top_k=top_k,
        similarity_gap=1.2,
        use_calibrated=use_calibrated,
    )
    pairs = {
        (ids_a[left_indices[item.left_idx]], ids_b[right_indices[item.right_idx]])
        for item in candidates
    }
    return round(len(pairs & positives) / max(1, len(positives)), 4)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("data/pet_join"))
    parser.add_argument("--out_dir", type=Path, default=Path("results_v2/pet_ablation_5seeds"))
    args = parser.parse_args()

    # Deliberately load only the non-blind split membership lists.
    members = json.loads((args.data_dir / "split_members.json").read_text(encoding="utf-8"))
    ids_a, items_a = load_side(args.data_dir / "left.csv")
    ids_b, items_b = load_side(args.data_dir / "right.csv")
    id2idx_a = {value: idx for idx, value in enumerate(ids_a)}
    id2idx_b = {value: idx for idx, value in enumerate(ids_b)}
    fit_pos = load_pos(args.data_dir / "train_fit.csv")
    cal_pos = load_pos(args.data_dir / "train_cal.csv")
    val_pos = load_pos(args.data_dir / "val_select.csv")
    fit_pos_idx = {(id2idx_a[left], id2idx_b[right]) for left, right in fit_pos}

    raw_a, hash_a = encode_modality("image", items_a, model_name="openai/clip-vit-base-patch32")
    raw_b, hash_b = encode_modality("image", items_b, model_name="openai/clip-vit-base-patch32")

    val_left = [id2idx_a[value] for value in members["val_select"]["left_ids"]]
    val_right = [id2idx_b[value] for value in members["val_select"]["right_ids"]]
    cal_left = [id2idx_a[value] for value in members["train_cal"]["left_ids"]]
    cal_right = [id2idx_b[value] for value in members["train_cal"]["right_ids"]]
    cal_left_lookup = {global_idx: local_idx for local_idx, global_idx in enumerate(cal_left)}
    cal_right_lookup = {global_idx: local_idx for local_idx, global_idx in enumerate(cal_right)}
    cal_pos_idx = {
        (cal_left_lookup[id2idx_a[left]], cal_right_lookup[id2idx_b[right]])
        for left, right in cal_pos
        if id2idx_a[left] in cal_left_lookup and id2idx_b[right] in cal_right_lookup
    }

    raw_recall = {
        str(k): candidate_recall(
            raw_a,
            raw_b,
            raw_a,
            raw_b,
            val_left,
            val_right,
            ids_a,
            ids_b,
            val_pos,
            k,
            False,
        )
        for k in TOP_KS
    }

    configs = {
        "naive_adapter_old": {
            "hidden_dim": 256,
            "dropout": 0.1,
            "weight_decay": 1e-2,
            "lr": 1e-3,
            "temperature": 0.07,
            "lambda_reg": 0.0,
            "dynamic_negatives": False,
            "early_stopping": False,
        },
        "calibrated_wo_anchor_reg": {
            "hidden_dim": 64,
            "dropout": 0.3,
            "weight_decay": 5e-2,
            "lr": 3e-4,
            "temperature": 0.12,
            "lambda_reg": 0.0,
            "dynamic_negatives": True,
            "early_stopping": True,
        },
        "calibrated_full": {
            "hidden_dim": 64,
            "dropout": 0.3,
            "weight_decay": 5e-2,
            "lr": 3e-4,
            "temperature": 0.12,
            "lambda_reg": 0.5,
            "dynamic_negatives": True,
            "early_stopping": True,
        },
    }

    per_seed = []
    for seed in SEEDS:
        seed_result = {
            "seed": seed,
            "raw_clip": {
                "recall": raw_recall,
                "best_epoch": None,
                "train_cal_r10_epoch0": None,
                "train_cal_r10_best": None,
            },
        }
        for name, config in configs.items():
            model, audit = train_calibrator(
                raw_a,
                raw_b,
                fit_pos_idx,
                top_m_neg=24,
                epochs=30,
                batch_size=128,
                seed=seed,
                monitor_emb_left=raw_a[cal_left],
                monitor_emb_right=raw_b[cal_right],
                monitor_pos_pairs=cal_pos_idx,
                **config,
            )
            cal_a = apply_calibrator(model, raw_a)
            cal_b = apply_calibrator(model, raw_b)
            recalls = {
                str(k): candidate_recall(
                    raw_a,
                    raw_b,
                    cal_a,
                    cal_b,
                    val_left,
                    val_right,
                    ids_a,
                    ids_b,
                    val_pos,
                    k,
                    True,
                )
                for k in TOP_KS
            }
            seed_result[name] = {
                "recall": recalls,
                "best_epoch": audit["best_epoch"],
                "train_cal_r10_epoch0": audit["train_cal_r10_epoch0"],
                "train_cal_r10_best": audit["train_cal_r10_best"],
                "audit": audit,
            }
        per_seed.append(seed_result)
        print(f"[OK] Completed seed {seed}")

    method_names = ["raw_clip", *configs.keys()]
    aggregates = {}
    for name in method_names:
        values = np.array([
            [float(record[name]["recall"][str(k)]) for k in TOP_KS]
            for record in per_seed
        ])
        aggregates[name] = {
            "mean": {str(k): round(float(values[:, idx].mean()), 4) for idx, k in enumerate(TOP_KS)},
            "sample_std": {str(k): round(float(values[:, idx].std(ddof=1)), 4) for idx, k in enumerate(TOP_KS)},
        }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "ablation_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "protocol": {
                    "dataset": "oxford_iiit_pet",
                    "modality": "image",
                    "eval_split": "val_select",
                    "seeds": SEEDS,
                    "top_k": TOP_KS,
                    "encoder_model": "openai/clip-vit-base-patch32",
                    "emb_hash_left": hash_a,
                    "emb_hash_right": hash_b,
                    "udf_mode": "none",
                    "test_blind_csv_read": False,
                },
                "configs": configs,
                "per_seed": per_seed,
                "aggregates": aggregates,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(7.0, 4.6), dpi=220)
    styles = {
        "raw_clip": ("Raw CLIP", "#7f8c8d", "o"),
        "naive_adapter_old": ("Naive Adapter (old)", "#c0392b", "x"),
        "calibrated_wo_anchor_reg": ("Calibrated w/o Anchor", "#e67e22", "s"),
        "calibrated_full": ("Calibrated Full", "#2471a3", "D"),
    }
    x = np.arange(len(TOP_KS))
    for name in method_names:
        mean = np.array([aggregates[name]["mean"][str(k)] for k in TOP_KS])
        std = np.array([aggregates[name]["sample_std"][str(k)] for k in TOP_KS])
        label, color, marker = styles[name]
        ax.errorbar(x, mean, yerr=std, marker=marker, lw=1.9, capsize=3, label=label, color=color)
    ax.set_xlabel("Top-k candidate budget")
    ax.set_ylabel("val_select Candidate Recall")
    ax.set_title("Oxford-IIIT Pet 5-Seed Calibrator Ablation")
    ax.set_xticks(x, [str(k) for k in TOP_KS])
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    # 右下角会遮挡 Naive Adapter (old) 在 k=10/20 附近的曲线，左上角为空白区域。
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    fig.tight_layout()
    figure_path = args.out_dir / "fig_pet_ablation_5seeds.png"
    fig.savefig(figure_path, dpi=220)
    plt.close(fig)
    print(f"[OK] Saved {summary_path}")
    print(f"[OK] Saved {figure_path}")


if __name__ == "__main__":
    main()
