"""Convert the public DeepMatcher DBLP-ACM distribution to the v2 layout."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [{key: value.strip() for key, value in row.items()} for row in csv.DictReader(stream)]


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> str:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return sha256(path)


def split_train(rows: list[dict[str, str]], seed: int) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    rng = np.random.default_rng(seed)
    by_label: dict[str, list[dict[str, str]]] = {"0": [], "1": []}
    for row in rows:
        by_label.setdefault(row["label"], []).append(row)
    fit, cal = [], []
    for label, label_rows in sorted(by_label.items()):
        order = rng.permutation(len(label_rows))
        cut = int(round(0.8 * len(label_rows)))
        fit.extend(label_rows[int(i)] for i in order[:cut])
        cal.extend(label_rows[int(i)] for i in order[cut:])
    rng.shuffle(fit)
    rng.shuffle(cal)
    return fit, cal


def make_members(rows: list[dict[str, str]]) -> dict[str, list[str]]:
    return {
        "left_ids": sorted({row["ltable_id"] for row in rows}, key=lambda value: int(value)),
        "right_ids": sorted({row["rtable_id"] for row in rows}, key=lambda value: int(value)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import tempfile
    import zipfile

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dblp_acm_extract_") as temp_dir:
        with zipfile.ZipFile(args.archive) as archive:
            archive.extractall(temp_dir)
        root = Path(temp_dir) / "exp_data"
        required = ["tableA.csv", "tableB.csv", "train.csv", "valid.csv", "test.csv"]
        missing = [name for name in required if not (root / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Archive missing required files: {missing}")

        table_a = read_csv(root / "tableA.csv")
        table_b = read_csv(root / "tableB.csv")
        train = read_csv(root / "train.csv")
        valid = read_csv(root / "valid.csv")
        test = read_csv(root / "test.csv")

    left_rows = [
        {
            "id": row["id"],
            "payload": " | ".join(row.get(field, "") for field in ("title", "authors", "venue", "year")),
        }
        for row in table_a
    ]
    right_rows = [
        {
            "id": row["id"],
            "payload": " | ".join(row.get(field, "") for field in ("title", "authors", "venue", "year")),
        }
        for row in table_b
    ]
    train_fit, train_cal = split_train(train, args.seed)
    split_rows = {
        "train_fit": train_fit,
        "train_cal": train_cal,
        "val_select": valid,
        "test_blind": test,
    }

    hashes = {
        "left.csv": write_csv(args.out_dir / "left.csv", ["id", "payload"], left_rows),
        "right.csv": write_csv(args.out_dir / "right.csv", ["id", "payload"], right_rows),
    }
    for split_name, rows in split_rows.items():
        hashes[f"{split_name}.csv"] = write_csv(
            args.out_dir / f"{split_name}.csv",
            ["left_id", "right_id", "label"],
            [
                {
                    "left_id": row["ltable_id"],
                    "right_id": row["rtable_id"],
                    "label": row["label"],
                }
                for row in rows
            ],
        )

    members = {split_name: make_members(rows) for split_name, rows in split_rows.items()}
    members_path = args.out_dir / "split_members.json"
    members_path.write_text(json.dumps(members, ensure_ascii=False, indent=2), encoding="utf-8")
    hashes["split_members.json"] = sha256(members_path)

    positive_pairs = {
        split_name: sum(row["label"] == "1" for row in rows)
        for split_name, rows in split_rows.items()
    }
    manifest = {
        "dataset": "dblp_acm_deepmatcher_structured",
        "modality": "text",
        "left_count": len(left_rows),
        "right_count": len(right_rows),
        "pair_rows": {split_name: len(rows) for split_name, rows in split_rows.items()},
        "positive_pairs": positive_pairs,
        "train_split_policy": "official train.csv stratified by label, deterministic 80/20 with seed",
        "seed": args.seed,
        "source_archive": str(args.archive),
        "source_archive_sha256": sha256(args.archive),
        "sha256": hashes,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Prepared DBLP-ACM in {args.out_dir}: L={len(left_rows)}, R={len(right_rows)}, pos={positive_pairs}")


if __name__ == "__main__":
    main()
