"""Offline Pet inductive/transductive drift comparison.

This script never opens test_blind.csv and never calls an API. It writes only to
an explicitly new output directory. The existing calibrator implementation is
imported unchanged.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spatial_join_v2 import apply_calibrator, encode_modality, generate_candidates, train_calibrator  # noqa: E402

SEEDS = [11, 29, 47, 83, 101]
TOP_KS = [1, 3, 5, 10, 20]
LAMBDAS = [0.5, 0.0]
POOL_NAMES = ["transductive", "inductive"]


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


def recall_at_k(
    raw_a: np.ndarray,
    raw_b: np.ndarray,
    cal_a: np.ndarray,
    cal_b: np.ndarray,
    left_indices: list[int],
    right_indices: list[int],
    ids_a: list[str],
    ids_b: list[str],
    positives: set[tuple[str, str]],
    k: int,
) -> float:
    candidates = generate_candidates(
        raw_a[left_indices], raw_b[right_indices], cal_a[left_indices], cal_b[right_indices],
        top_k=k, similarity_gap=1.2, use_calibrated=True,
    )
    pairs = {(ids_a[left_indices[c.left_idx]], ids_b[right_indices[c.right_idx]]) for c in candidates}
    return float(len(pairs & positives) / max(1, len(positives)))


def drift_stats(raw_a: np.ndarray, raw_b: np.ndarray, cal_a: np.ndarray, cal_b: np.ndarray) -> dict[str, float]:
    raw = np.vstack([raw_a, raw_b]).astype(np.float64)
    cal = np.vstack([cal_a, cal_b]).astype(np.float64)
    displacement = 1.0 - np.sum(raw * cal, axis=1)
    return {
        "mean_cosine_displacement": float(np.mean(displacement)),
        "max_cosine_displacement": float(np.max(displacement)),
        "left_mean_cosine_displacement": float(np.mean(1.0 - np.sum(raw_a * cal_a, axis=1))),
        "left_max_cosine_displacement": float(np.max(1.0 - np.sum(raw_a * cal_a, axis=1))),
        "right_mean_cosine_displacement": float(np.mean(1.0 - np.sum(raw_b * cal_b, axis=1))),
        "right_max_cosine_displacement": float(np.max(1.0 - np.sum(raw_b * cal_b, axis=1))),
    }


def aggregate(per_seed: list[dict], metric_getter) -> dict[str, float]:
    values = np.asarray([metric_getter(item) for item in per_seed], dtype=float)
    return {"mean": float(values.mean()), "sample_std": float(values.std(ddof=1))}


def paired_summary(per_seed: list[dict], left: str, right: str, getter) -> dict:
    diffs = np.asarray([getter(item[left]) - getter(item[right]) for item in per_seed], dtype=float)
    return {
        "left_minus_right": f"{left} - {right}",
        "mean": float(diffs.mean()),
        "sample_std": float(diffs.std(ddof=1)),
        "per_seed": {str(item["seed"]): float(getter(item[left]) - getter(item[right])) for item in per_seed},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("data/pet_join"))
    parser.add_argument("--out_dir", type=Path, default=Path("results_v2/pet_inductive_drift_5seeds"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if (args.out_dir / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing result: {args.out_dir / 'summary.json'}")

    members = json.loads((args.data_dir / "split_members.json").read_text(encoding="utf-8"))
    ids_a, items_a = load_side(args.data_dir / "left.csv")
    ids_b, items_b = load_side(args.data_dir / "right.csv")
    id2idx_a = {value: idx for idx, value in enumerate(ids_a)}
    id2idx_b = {value: idx for idx, value in enumerate(ids_b)}
    fit_pos = load_pos(args.data_dir / "train_fit.csv")
    cal_pos = load_pos(args.data_dir / "train_cal.csv")
    val_pos = load_pos(args.data_dir / "val_select.csv")

    raw_a, hash_a = encode_modality("image", items_a, model_name="openai/clip-vit-base-patch32", device=args.device)
    raw_b, hash_b = encode_modality("image", items_b, model_name="openai/clip-vit-base-patch32", device=args.device)

    fit_left = [id2idx_a[x] for x in members["train_fit"]["left_ids"]]
    fit_right = [id2idx_b[x] for x in members["train_fit"]["right_ids"]]
    cal_left = [id2idx_a[x] for x in members["train_cal"]["left_ids"]]
    cal_right = [id2idx_b[x] for x in members["train_cal"]["right_ids"]]
    val_left = [id2idx_a[x] for x in members["val_select"]["left_ids"]]
    val_right = [id2idx_b[x] for x in members["val_select"]["right_ids"]]
    fit_left_lookup = {global_idx: local_idx for local_idx, global_idx in enumerate(fit_left)}
    fit_right_lookup = {global_idx: local_idx for local_idx, global_idx in enumerate(fit_right)}
    fit_pos_global = {(id2idx_a[l], id2idx_b[r]) for l, r in fit_pos}
    fit_pos_local = {(fit_left_lookup[l], fit_right_lookup[r]) for l, r in fit_pos_global}
    cal_left_lookup = {global_idx: local_idx for local_idx, global_idx in enumerate(cal_left)}
    cal_right_lookup = {global_idx: local_idx for local_idx, global_idx in enumerate(cal_right)}
    cal_pos_local = {
        (cal_left_lookup[id2idx_a[l]], cal_right_lookup[id2idx_b[r]])
        for l, r in cal_pos
        if id2idx_a[l] in cal_left_lookup and id2idx_b[r] in cal_right_lookup
    }

    per_seed: list[dict] = []
    for seed in SEEDS:
        record = {"seed": seed}
        for pool in POOL_NAMES:
            for lambda_reg in LAMBDAS:
                key = f"{pool}_lambda_{str(lambda_reg).replace('.', '_')}"
                if pool == "transductive":
                    train_a, train_b, train_pos = raw_a, raw_b, fit_pos_global
                else:
                    train_a, train_b, train_pos = raw_a[fit_left], raw_b[fit_right], fit_pos_local
                model, audit = train_calibrator(
                    train_a,
                    train_b,
                    train_pos,
                    top_m_neg=24,
                    epochs=30,
                    batch_size=128,
                    lambda_reg=lambda_reg,
                    monitor_emb_left=raw_a[cal_left],
                    monitor_emb_right=raw_b[cal_right],
                    monitor_pos_pairs=cal_pos_local,
                    seed=seed,
                    device=args.device,
                )
                cal_a = apply_calibrator(model, raw_a, device=args.device)
                cal_b = apply_calibrator(model, raw_b, device=args.device)
                recalls = {
                    str(k): recall_at_k(raw_a, raw_b, cal_a, cal_b, val_left, val_right, ids_a, ids_b, val_pos, k)
                    for k in TOP_KS
                }
                record[key] = {
                    "recall": recalls,
                    "drift": drift_stats(raw_a[val_left], raw_b[val_right], cal_a[val_left], cal_b[val_right]),
                    "audit": audit,
                }
                print(f"[OK] seed={seed} pool={pool} lambda_reg={lambda_reg}")
        per_seed.append(record)

    aggregates: dict[str, dict] = {}
    keys = [f"{pool}_lambda_{str(lam).replace('.', '_')}" for pool in POOL_NAMES for lam in LAMBDAS]
    for key in keys:
        aggregates[key] = {
            "recall": {
                "mean": {str(k): float(np.mean([r[key]["recall"][str(k)] for r in per_seed])) for k in TOP_KS},
                "sample_std": {str(k): float(np.std([r[key]["recall"][str(k)] for r in per_seed], ddof=1)) for k in TOP_KS},
            },
            "drift": {
                metric: aggregate(per_seed, lambda item, key=key, metric=metric: item[key]["drift"][metric])
                for metric in drift_stats(raw_a[val_left], raw_b[val_right], raw_a[val_left], raw_b[val_right])
            },
        }

    paired: dict[str, dict] = {}
    for pool in POOL_NAMES:
        a = f"{pool}_lambda_0_5"; b = f"{pool}_lambda_0_0"
        for metric in ["mean_cosine_displacement", "max_cosine_displacement"]:
            paired[f"{a}_minus_{b}_{metric}"] = paired_summary(per_seed, a, b, lambda x, m=metric: x["drift"][m])
        for k in TOP_KS:
            paired[f"{a}_minus_{b}_R@{k}"] = paired_summary(per_seed, a, b, lambda x, k=k: x["recall"][str(k)])
    for lambda_key in ["0_5", "0_0"]:
        a = f"inductive_lambda_{lambda_key}"; b = f"transductive_lambda_{lambda_key}"
        for metric in ["mean_cosine_displacement", "max_cosine_displacement"]:
            paired[f"{a}_minus_{b}_{metric}"] = paired_summary(per_seed, a, b, lambda x, m=metric: x["drift"][m])
        for k in TOP_KS:
            paired[f"{a}_minus_{b}_R@{k}"] = paired_summary(per_seed, a, b, lambda x, k=k: x["recall"][str(k)])

    args.out_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "protocol": {
            "dataset": "oxford_iiit_pet",
            "eval_split": "val_select",
            "seeds": SEEDS,
            "top_k": TOP_KS,
            "encoder_model": "openai/clip-vit-base-patch32",
            "embedding_hash_left": hash_a,
            "embedding_hash_right": hash_b,
            "transductive_negative_pool": "all raw_a/raw_b vectors, labels only from train_fit",
            "inductive_negative_pool": "raw_a[train_fit.left_ids] and raw_b[train_fit.right_ids] only",
            "test_blind_csv_read": False,
            "udf_mode": "none",
            "api_calls": 0,
            "drift_definition": "1 - cosine(raw_vector, calibrated_vector), combined over val_select left and right vectors",
        },
        "configs": {key: {"pool": pool, "lambda_reg": lam} for pool in POOL_NAMES for lam in LAMBDAS for key in [f"{pool}_lambda_{str(lam).replace('.', '_')}"]},
        "per_seed": per_seed,
        "aggregates": aggregates,
        "paired_differences": paired,
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
