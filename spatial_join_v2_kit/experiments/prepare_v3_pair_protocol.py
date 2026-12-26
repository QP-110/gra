"""Create immutable v3 data views with labelled negatives for all four splits."""
from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_join_v2.protocol_v3 import validate_dataset_dir
NAMES = ["dblp_acm_entity_disjoint", "abt_buy_entity_disjoint", "walmart_amazon_entity_disjoint", "paws_join", "pet_join"]
SPLITS = ["train_fit", "train_cal", "val_select", "test_blind"]


def rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path, data):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["left_id", "right_id", "label"])
        w.writeheader()
        w.writerows(data)


def pet_class(payload):
    name = Path(payload).stem
    import re
    m = re.match(r"^(.*)_\d+$", name)
    return m.group(1).lower() if m else name.lower()


def make_negatives(name, split, positives, left_ids, right_ids, payload_l, payload_r, target):
    target = max(0, int(target))
    if target == 0:
        return []
    positive_keys = {(r["left_id"], r["right_id"]) for r in positives if r["label"] == "1"}
    existing = {(r["left_id"], r["right_id"]) for r in positives}
    rng = random.Random(8675309 + sum(map(ord, name + split)))
    if name != "pet_join":
        # Unlisted cross-products are nonmatches under the closed-world ER task.
        chosen = set()
        while len(chosen) < target:
            pair = (rng.choice(left_ids), rng.choice(right_ids))
            if pair not in existing:
                chosen.add(pair)
        return [{"left_id": a, "right_id": b, "label": "0"} for a, b in sorted(chosen)]
    class_l, class_r = dict(zip(left_ids, map(pet_class, payload_l))), dict(zip(right_ids, map(pet_class, payload_r)))
    chosen = set()
    while len(chosen) < target:
        pair = (rng.choice(left_ids), rng.choice(right_ids))
        if pair not in existing and class_l[pair[0]] != class_r[pair[1]]:
            chosen.add(pair)
    return [{"left_id": a, "right_id": b, "label": "0"} for a, b in sorted(chosen)]


def main():
    outroot = ROOT / "data" / "v3"
    outroot.mkdir(exist_ok=True)
    summaries = {}
    for name in NAMES:
        source = ROOT / "data" / name
        target = outroot / name
        target.mkdir(exist_ok=True)
        for side in ("left", "right"):
            (target / f"{side}.csv").write_bytes((source / f"{side}.csv").read_bytes())
        members = json.loads((source / "split_members.json").read_text(encoding="utf-8"))
        source_manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
        sides = {s: rows(target / f"{s}.csv") for s in ("left", "right")}
        # Store the complete positive truth relation separately. It is opened
        # only after the blind prediction files have been frozen and hashed.
        if (source / "full_positive_pairs.csv").is_file():
            (target / "full_positive_pairs.csv").write_bytes((source / "full_positive_pairs.csv").read_bytes())
        else:
            positive = sorted({(r["left_id"], r["right_id"])
                               for split in SPLITS for r in rows(source / f"{split}.csv")
                               if r["label"] == "1"})
            with (target / "full_positive_pairs.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["left_id", "right_id"])
                w.writeheader()
                w.writerows({"left_id": a, "right_id": b} for a, b in positive)
        ids = {s: [r["id"] for r in sides[s]] for s in sides}
        payloads = {s: {r["id"]: r["payload"] for r in sides[s]} for s in sides}
        out_counts = {}
        for split in SPLITS:
            original = rows(source / f"{split}.csv")
            pos_n = sum(r["label"] == "1" for r in original)
            neg_n = sum(r["label"] == "0" for r in original)
            if neg_n >= pos_n:
                expanded = original
            else:
                split_l, split_r = members[split]["left_ids"], members[split]["right_ids"]
                neg = make_negatives(name, split, original, split_l, split_r,
                                     [payloads["left"][x] for x in split_l],
                                     [payloads["right"][x] for x in split_r], pos_n - neg_n)
                expanded = original + neg
            write_rows(target / f"{split}.csv", expanded)
            out_counts[split] = {"rows": len(expanded), "positive": sum(x["label"] == "1" for x in expanded),
                                 "negative": sum(x["label"] == "0" for x in expanded)}
        (target / "split_members.json").write_text(json.dumps(members, indent=2), encoding="utf-8")
        (target / "manifest.json").write_text(json.dumps(source_manifest, indent=2), encoding="utf-8")
        audit = validate_dataset_dir(target)
        manifest = {"dataset": name, "base_manifest": source_manifest,
                    "pair_protocol": "preserve source-labelled rows; where absent, add deterministic equal-count negatives within split; Pet negatives use distinct breed labels",
                    "negative_sampling_seed": "8675309 + sum(ord(dataset+split))",
                    "pair_rows": out_counts, "overlap_checks": audit["overlap_checks"],
                    "full_positive_pairs": sum(1 for _ in rows(target / "full_positive_pairs.csv")),
                    "full_table_rows": {s: len(rows(target / f"{s}.csv")) for s in ("left", "right")},
                    "split_sha256": audit["nonblind_split_sha256"]}
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        summaries[name] = manifest
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()

