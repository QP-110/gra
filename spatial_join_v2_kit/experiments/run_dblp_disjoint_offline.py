"""Offline entity-disjoint DBLP-ACM diagnostic.

The re-split is built only from the non-blind source splits train_fit,
train_cal, and val_select. The original test_blind.csv is never opened. Positive
bipartite components are assigned to disjoint splits, and a pair is retained
only when both endpoint objects have the same assigned split.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spatial_join_v2 import (  # noqa: E402
    MockPairUDF,
    apply_calibrator,
    build_pair_features,
    compute_ece,
    encode_modality,
    evaluate_predictions,
    fit_calibrated_scorer,
    generate_candidates,
    route_candidates,
    select_dual_thresholds,
    train_calibrator,
)
from spatial_join_v2.calibrator_v2 import CandidateRecord  # noqa: E402

SPLITS = ["train_fit", "train_cal", "val_select", "test_blind"]
SOURCE_SPLITS = ["train_fit", "train_cal", "val_select"]
TOP_KS = [1, 3, 5, 10, 20]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [{k: (v or "").strip() for k, v in row.items()} for row in csv.DictReader(stream)]


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["left_id", "right_id", "label"])
        writer.writeheader()
        writer.writerows(rows)


def write_side(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "payload"])
        writer.writeheader()
        writer.writerows(rows)


def load_pos(path: Path) -> set[tuple[str, str]]:
    return {(r["left_id"], r["right_id"]) for r in read_csv(path) if r["label"] == "1"}


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, value: str) -> str:
        self.parent.setdefault(value, value)
        if self.parent[value] != value:
            self.parent[value] = self.find(self.parent[value])
        return self.parent[value]

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def assign_components(rows: list[dict[str, str]]) -> tuple[dict[tuple[str, str], str], dict[str, int]]:
    uf = UnionFind()
    positives = [r for r in rows if r["label"] == "1"]
    for row in positives:
        uf.union(f"L:{row['left_id']}", f"R:{row['right_id']}")
    roots = sorted({uf.find(f"L:{r['left_id']}") for r in positives})
    weights = [0.60, 0.15, 0.15, 0.10]
    counts = [int(len(roots) * weight) for weight in weights]
    counts[0] += len(roots) - sum(counts)
    root_to_split: dict[str, str] = {}
    cursor = 0
    for split, count in zip(SPLITS, counts):
        for root in roots[cursor : cursor + count]:
            root_to_split[root] = split
        cursor += count

    object_to_split: dict[tuple[str, str], str] = {}
    for row in rows:
        for field, side in (("left_id", "L"), ("right_id", "R")):
            key = (side, row[field])
            node = f"{side}:{row[field]}"
            if node in uf.parent:
                object_to_split[key] = root_to_split[uf.find(node)]
    # Objects occurring only in negative pairs receive a deterministic singleton group.
    for row in rows:
        for field, side in (("left_id", "L"), ("right_id", "R")):
            key = (side, row[field])
            if key not in object_to_split:
                digest = hashlib.sha256(f"{side}:{row[field]}".encode("utf-8")).digest()
                object_to_split[key] = SPLITS[int.from_bytes(digest[:4], "big") % len(SPLITS)]
    return object_to_split, {split: counts[idx] for idx, split in enumerate(SPLITS)}


def build_entity_disjoint_data(source_dir: Path, out_dir: Path) -> dict:
    if out_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing data directory: {out_dir}")
    source_rows = {split: read_csv(source_dir / f"{split}.csv") for split in SOURCE_SPLITS}
    all_rows = [row for split in SOURCE_SPLITS for row in source_rows[split]]
    object_to_split, component_counts = assign_components(all_rows)

    split_rows: dict[str, list[dict[str, str]]] = {split: [] for split in SPLITS}
    seen: dict[str, set[tuple[str, str, str]]] = {split: set() for split in SPLITS}
    discarded = 0
    for row in all_rows:
        left_split = object_to_split[("L", row["left_id"])]
        right_split = object_to_split[("R", row["right_id"])]
        if left_split != right_split:
            discarded += 1
            continue
        key = (row["left_id"], row["right_id"], row["label"])
        if key not in seen[left_split]:
            split_rows[left_split].append(row)
            seen[left_split].add(key)

    members = {
        split: {
            "left_ids": sorted({row["left_id"] for row in split_rows[split]}, key=lambda value: int(value) if value.isdigit() else value),
            "right_ids": sorted({row["right_id"] for row in split_rows[split]}, key=lambda value: int(value) if value.isdigit() else value),
        }
        for split in SPLITS
    }
    for i, left_split in enumerate(SPLITS):
        for right_split in SPLITS[i + 1 :]:
            if set(members[left_split]["left_ids"]) & set(members[right_split]["left_ids"]):
                raise AssertionError(f"left object overlap: {left_split}/{right_split}")
            if set(members[left_split]["right_ids"]) & set(members[right_split]["right_ids"]):
                raise AssertionError(f"right object overlap: {left_split}/{right_split}")

    out_dir.mkdir(parents=True)
    for name in ("left.csv", "right.csv"):
        shutil.copy2(source_dir / name, out_dir / name)
    for split in SPLITS:
        write_csv(out_dir / f"{split}.csv", split_rows[split])
    (out_dir / "split_members.json").write_text(json.dumps(members, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest = {
        "dataset": "dblp_acm_entity_disjoint_offline",
        "source_dir": str(source_dir),
        "source_splits_used": SOURCE_SPLITS,
        "source_test_blind_csv_read": False,
        "split_policy": "positive bipartite components and deterministic singleton assignment, ratios 0.60/0.15/0.15/0.10",
        "component_counts": component_counts,
        "discarded_cross_split_rows": discarded,
        "pair_rows": {split: len(split_rows[split]) for split in SPLITS},
        "positive_pairs": {split: sum(row["label"] == "1" for row in split_rows[split]) for split in SPLITS},
        "members": {split: {"left": len(members[split]["left_ids"]), "right": len(members[split]["right_ids"])} for split in SPLITS},
        "overlap_checks": {
            f"{left}/{right}": {
                "left_intersection": len(set(members[left]["left_ids"]) & set(members[right]["left_ids"])),
                "right_intersection": len(set(members[left]["right_ids"]) & set(members[right]["right_ids"])),
            }
            for i, left in enumerate(SPLITS) for right in SPLITS[i + 1 :]
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def side_rows(path: Path) -> tuple[list[str], list[str]]:
    rows = read_csv(path)
    return [r["id"] for r in rows], [r["payload"] for r in rows]


def split_indices(members: dict, split: str, id2a: dict[str, int], id2b: dict[str, int]) -> tuple[list[int], list[int]]:
    return ([id2a[x] for x in members[split]["left_ids"]], [id2b[x] for x in members[split]["right_ids"]])


def candidates_for_split(
    split: str,
    members: dict,
    id2a: dict[str, int],
    id2b: dict[str, int],
    raw_a: np.ndarray,
    raw_b: np.ndarray,
    cal_a: np.ndarray,
    cal_b: np.ndarray,
    k: int,
    use_calibrated: bool,
) -> list[CandidateRecord]:
    left_indices, right_indices = split_indices(members, split, id2a, id2b)
    local = generate_candidates(
        raw_a[left_indices], raw_b[right_indices], cal_a[left_indices], cal_b[right_indices],
        top_k=k, similarity_gap=1.2, use_calibrated=use_calibrated,
    )
    return [CandidateRecord(
        left_idx=left_indices[item.left_idx], right_idx=right_indices[item.right_idx], rank=item.rank,
        raw_cos=item.raw_cos, cal_cos=item.cal_cos, cal_margin_to_top1=item.cal_margin_to_top1,
    ) for item in local]


def pair_set(candidates: list[CandidateRecord], ids_a: list[str], ids_b: list[str]) -> list[tuple[str, str]]:
    return [(ids_a[item.left_idx], ids_b[item.right_idx]) for item in candidates]


def labels(candidates: list[CandidateRecord], ids_a: list[str], ids_b: list[str], truth: set[tuple[str, str]]) -> np.ndarray:
    return np.asarray([(ids_a[item.left_idx], ids_b[item.right_idx]) in truth for item in candidates], dtype=np.int32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=Path, default=Path("data/dblp_acm_join"))
    parser.add_argument("--out_data", type=Path, default=Path("data/dblp_acm_entity_disjoint"))
    parser.add_argument("--out_dir", type=Path, default=Path("results_v2/dblp_acm_entity_disjoint_offline"))
    parser.add_argument("--udf", choices=["mock"], default="mock")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if (args.out_dir / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing result: {args.out_dir / 'summary.json'}")

    manifest = build_entity_disjoint_data(args.data_dir, args.out_data)
    ids_a, items_a = side_rows(args.out_data / "left.csv")
    ids_b, items_b = side_rows(args.out_data / "right.csv")
    id2a, id2b = {x: i for i, x in enumerate(ids_a)}, {x: i for i, x in enumerate(ids_b)}
    members = json.loads((args.out_data / "split_members.json").read_text(encoding="utf-8"))
    raw_a, hash_a = encode_modality("text", items_a, model_name="BAAI/bge-small-en-v1.5")
    raw_b, hash_b = encode_modality("text", items_b, model_name="BAAI/bge-small-en-v1.5")

    fit_left, fit_right = split_indices(members, "train_fit", id2a, id2b)
    cal_left, cal_right = split_indices(members, "train_cal", id2a, id2b)
    val_left, val_right = split_indices(members, "val_select", id2a, id2b)
    fit_pos = load_pos(args.out_data / "train_fit.csv")
    cal_pos = load_pos(args.out_data / "train_cal.csv")
    val_pos = load_pos(args.out_data / "val_select.csv")
    fit_lu, fit_ru = {x: i for i, x in enumerate(fit_left)}, {x: i for i, x in enumerate(fit_right)}
    cal_lu, cal_ru = {x: i for i, x in enumerate(cal_left)}, {x: i for i, x in enumerate(cal_right)}
    fit_pos_local = {(fit_lu[id2a[l]], fit_ru[id2b[r]]) for l, r in fit_pos}
    cal_pos_local = {(cal_lu[id2a[l]], cal_ru[id2b[r]]) for l, r in cal_pos}

    model, audit = train_calibrator(
        raw_a[fit_left], raw_b[fit_right], fit_pos_local,
        top_m_neg=24, epochs=30, batch_size=128,
        monitor_emb_left=raw_a[cal_left], monitor_emb_right=raw_b[cal_right],
        monitor_pos_pairs=cal_pos_local, seed=args.seed,
    )
    cal_a, cal_b = apply_calibrator(model, raw_a), apply_calibrator(model, raw_b)

    recall = {"raw": {}, "calibrated": {}, "delta_calibrated_minus_raw": {}}
    for k in TOP_KS:
        raw_pairs = set(pair_set(candidates_for_split("val_select", members, id2a, id2b, raw_a, raw_b, cal_a, cal_b, k, False), ids_a, ids_b))
        cal_pairs = set(pair_set(candidates_for_split("val_select", members, id2a, id2b, raw_a, raw_b, cal_a, cal_b, k, True), ids_a, ids_b))
        recall["raw"][str(k)] = float(len(raw_pairs & val_pos) / max(1, len(val_pos)))
        recall["calibrated"][str(k)] = float(len(cal_pairs & val_pos) / max(1, len(val_pos)))
        recall["delta_calibrated_minus_raw"][str(k)] = recall["calibrated"][str(k)] - recall["raw"][str(k)]

    fit_candidates = candidates_for_split("train_fit", members, id2a, id2b, raw_a, raw_b, cal_a, cal_b, 5, True)
    cal_candidates = candidates_for_split("train_cal", members, id2a, id2b, raw_a, raw_b, cal_a, cal_b, 5, True)
    val_candidates = candidates_for_split("val_select", members, id2a, id2b, raw_a, raw_b, cal_a, cal_b, 5, True)
    x_fit = build_pair_features(fit_candidates, items_a, items_b, modality="text")
    x_cal = build_pair_features(cal_candidates, items_a, items_b, modality="text")
    x_val = build_pair_features(val_candidates, items_a, items_b, modality="text")
    y_fit = labels(fit_candidates, ids_a, ids_b, fit_pos)
    y_cal = labels(cal_candidates, ids_a, ids_b, cal_pos)
    y_val = labels(val_candidates, ids_a, ids_b, val_pos)
    base, platt = fit_calibrated_scorer(x_fit, y_fit, x_cal, y_cal, seed=args.seed)
    raw_probs_cal = base.predict_proba(x_cal)[:, 1]
    platt_probs_cal = platt.predict_proba(x_cal)[:, 1]
    raw_probs_val = base.predict_proba(x_val)[:, 1]
    platt_probs_val = platt.predict_proba(x_val)[:, 1]
    ece = {
        "raw_gbdt": compute_ece(raw_probs_val, y_val)[0],
        "platt": compute_ece(platt_probs_val, y_val)[0],
    }
    tau_l, tau_h = select_dual_thresholds(platt_probs_cal, y_cal, 0.02, 0.02)
    decisions = route_candidates(platt_probs_val, tau_l, tau_h).tolist()
    val_pairs = pair_set(val_candidates, ids_a, ids_b)
    review_items = [(l, r, items_a[id2a[l]], items_b[id2b[r]]) for (l, r), decision in zip(val_pairs, decisions) if decision == "review"]
    args.out_dir.mkdir(parents=True, exist_ok=False)
    udf = MockPairUDF(val_pos, noise_rate=0.0, seed=args.seed)
    reviewed = udf.verify_batch(review_items, args.out_dir / "val_mock_udf.jsonl")
    pred_pairs = {
        pair for pair, decision in zip(val_pairs, decisions) if decision == "accept"
    } | {pair for pair, pred in reviewed.items() if pred}
    metrics = evaluate_predictions(val_pairs, decisions, pred_pairs, val_pos)
    summary = {
        "protocol": {
            "dataset": "dblp_acm_entity_disjoint_offline",
            "eval_split": "val_select",
            "source_test_blind_csv_read": False,
            "test_blind_labels_used": False,
            "udf_mode": args.udf,
            "api_calls": 0,
            "negative_pool": "train_fit objects only",
            "embedding_model": "BAAI/bge-small-en-v1.5",
            "embedding_hash_left": hash_a,
            "embedding_hash_right": hash_b,
            "candidate_top_k_curve": TOP_KS,
            "scored_top_k": 5,
        },
        "data_manifest": manifest,
        "calibrator_audit": audit,
        "candidate_recall": recall,
        "val_select_ece": ece,
        "val_select_routing": {
            "tau_l": tau_l,
            "tau_h": tau_h,
            "metrics_with_mock_udf": metrics,
            "mock_udf_stats": udf.stats,
        },
        "counts": {
            "fit_candidates": len(fit_candidates),
            "cal_candidates": len(cal_candidates),
            "val_candidates": len(val_candidates),
            "fit_positive_pairs": len(fit_pos),
            "cal_positive_pairs": len(cal_pos),
            "val_positive_pairs": len(val_pos),
        },
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {args.out_data}")
    print(f"[OK] wrote {args.out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
