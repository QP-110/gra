"""Leakage checks and write-before-read helpers for v3 experiments."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

SPLITS = ("train_fit", "train_cal", "val_select", "test_blind")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def validate_entity_disjoint(split_members: dict) -> dict:
    missing = [name for name in SPLITS if name not in split_members]
    if missing:
        raise ValueError(f"missing split members {missing}")
    overlaps = {}
    for i, left in enumerate(SPLITS):
        for right in SPLITS[i + 1 :]:
            left_l = set(split_members[left].get("left_ids", split_members[left].get("left", [])))
            right_l = set(split_members[right].get("left_ids", split_members[right].get("left", [])))
            left_r = set(split_members[left].get("right_ids", split_members[left].get("right", [])))
            right_r = set(split_members[right].get("right_ids", split_members[right].get("right", [])))
            overlaps[f"{left}/{right}"] = {
                "left_intersection": len(left_l & right_l),
                "right_intersection": len(left_r & right_r),
            }
    bad = {k: v for k, v in overlaps.items() if v["left_intersection"] or v["right_intersection"]}
    if bad:
        raise ValueError(f"entity overlap detected: {bad}")
    return overlaps


def validate_dataset_dir(dataset_dir: str | Path) -> dict:
    root = Path(dataset_dir)
    manifest_path, members_path = root / "manifest.json", root / "split_members.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    members = json.loads(members_path.read_text(encoding="utf-8"))
    hashes = {}
    # Do not open the label-bearing test_blind.csv before frozen predictions.
    # Its expected hash is preserved in the source manifest. Pairwise 0/0
    # object disjointness is checked from split_members.json without labels.
    for split in SPLITS[:-1]:
        path = root / f"{split}.csv"
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[path.name] = sha256_file(path)
    overlaps = validate_entity_disjoint(members)
    return {"dataset": root.name, "overlap_checks": overlaps, "nonblind_split_sha256": hashes,
            "manifest_protocol": manifest.get("split_policy", manifest.get("protocol"))}


def freeze_predictions_then_score(
    prediction_rows: list[dict], prediction_path: str | Path, test_csv_path: str | Path
) -> tuple[list[dict], str]:
    """Persist/hash all blind predictions, then open test_blind.csv exactly once."""
    out = Path(prediction_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as stream:
        for row in prediction_rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    digest = sha256_file(out)
    # JSONL is the required machine-readable prediction artifact.
    if out.suffix != ".jsonl":
        raise ValueError("prediction_path must end in .jsonl")
    pred_by_key = {(str(r["left_id"]), str(r["right_id"])): r for r in prediction_rows}
    scored = []
    with Path(test_csv_path).open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (str(row["left_id"]), str(row["right_id"]))
            pred = pred_by_key.get(key)
            if pred is not None:
                scored.append({**pred, "label": int(row["label"])})
    return scored, digest


def freeze_prediction_batch_then_score(
    prediction_batches: dict[str, list[dict]], test_csv_path: str | Path
) -> tuple[dict[str, list[dict]], dict[str, str]]:
    """Write and hash every named JSONL, then open test_blind.csv once total."""
    prediction_by_name = {}
    hashes = {}
    for name, rows in prediction_batches.items():
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        hashes[str(path)] = sha256_file(path)
        prediction_by_name[str(path)] = {
            (str(r["left_id"]), str(r["right_id"])): r for r in rows
        }
    scored = {name: [] for name in prediction_by_name}
    with Path(test_csv_path).open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = (str(row["left_id"]), str(row["right_id"]))
            label = int(row["label"])
            for name, lookup in prediction_by_name.items():
                pred = lookup.get(key)
                scored[name].append({"left_id": key[0], "right_id": key[1], "label": label,
                                     **(pred or {"rank": None, "route": "candidate_miss", "predicted_match": False})})
    return scored, hashes


def freeze_full_table_predictions_then_score(
    prediction_batches: dict[str, list[dict]],
    full_positive_pairs_csv: str | Path,
    test_left_ids: list[str],
    full_right_ids: list[str],
    top_ks=(5, 10, 20),
    test_blind_csv: str | Path | None = None,
) -> tuple[dict[str, dict], dict[str, str]]:
    """Hash all Top-K predictions before reading complete positive ER truth.

    Unlisted pairs are negatives under the documented closed-world assumption.
    Missed positives are counted as false negatives, and mock review resolves
    reviewed candidates perfectly.
    """
    pred_by_name, hashes = {}, {}
    for name, rows in prediction_batches.items():
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        hashes[str(path)] = sha256_file(path)
        pred_by_name[str(path)] = {(str(r["left_id"]), str(r["right_id"])): r for r in rows}
    # This is the unique read of test_blind.csv, after predictions are persisted
    # and hash-locked. The complete positive relation is read afterward because
    # closed-world scoring needs positives that may not occur in Top-K rows.
    if test_blind_csv is not None:
        with Path(test_blind_csv).open("r", encoding="utf-8-sig", newline="") as stream:
            blind_rows = list(csv.DictReader(stream))
        observed_left = {str(r["left_id"]) for r in blind_rows}
        if observed_left != set(test_left_ids):
            raise ValueError("test_blind.csv left entities do not match the sealed query set")
    with Path(full_positive_pairs_csv).open("r", encoding="utf-8-sig", newline="") as stream:
        positives = {(str(r["left_id"]), str(r["right_id"])) for r in csv.DictReader(stream)
                     if str(r["left_id"]) in set(test_left_ids)}
    if any(r not in set(full_right_ids) for _, r in positives):
        raise ValueError("full positive truth references a right entity absent from full tableB")
    universe = len(test_left_ids) * len(full_right_ids)
    positive_count = len(positives)
    negative_count = universe - positive_count
    out = {}
    for name, lookup in pred_by_name.items():
        tp = fp = fn = review = accept = reject = 0
        at_k = {int(k): 0 for k in top_ks}
        for key, row in lookup.items():
            is_positive = key in positives
            route = row.get("route", "accept" if row.get("predicted_match") else "reject")
            rank = row.get("rank")
            if is_positive and rank is not None:
                for k in at_k:
                    at_k[k] += int(int(rank) < k)
            if route == "review":
                review += 1
                tp += int(is_positive)
            elif route == "accept":
                accept += 1
                tp += int(is_positive)
                fp += int(not is_positive)
            else:
                reject += 1
                fn += int(is_positive)
        # Every positive omitted from Top-K is an implicit rejection.
        retrieved_positive = sum(1 for key in lookup if key in positives)
        fn += positive_count - retrieved_positive
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, positive_count)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        out[name] = {
            "candidate_recall_at_k": {str(k): at_k[k] / max(1, positive_count) for k in at_k},
            "f1_mock_review_oracle": f1, "precision_mock_review_oracle": precision,
            "recall_mock_review_oracle": recall,
            "review_rate_full_pair_universe": review / max(1, universe),
            "review_rate_over_topk_candidates": review / max(1, len(lookup)),
            "accept_fpr": fp / max(1, negative_count),
            "reject_fnr": fn / max(1, positive_count),
            "positive_pairs": positive_count, "negative_pairs": negative_count,
            "full_pair_universe": universe, "topk_predictions": len(lookup),
            "auto_accepts": accept, "auto_rejects": reject,
            "prediction_sha256": hashes[name],
        }
    return out, hashes

