"""Download hash-verified MatchBench data and create strict four-way splits."""
from __future__ import annotations

import csv
import hashlib
import json
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://huggingface.co/datasets/matchbench/{name}/resolve/main/{file}"
FILES = {
    "Abt-Buy": {
        "tableA.csv": ("be0330e7170e392c6977730b2d25859f17b5e5d7", 329768),
        "tableB.csv": ("495064f20130aa4ba0e3c59346e57f769dad3f5e", 105197),
        "train.csv": ("4f27b4a3fc2229af752ea91a2a01c0fc073894bd", 57214),
        "valid.csv": ("2dcbbb5492ba22c2fb48f003e15d4f437e4314a4", 19125),
        "test.csv": ("571256b4eff19ebea22478cc0ea45210b0e06294", 19154),
    },
    "Walmart-Amazon": {
        "tableA.csv": ("664b11aa6d543b67590359577aa8595aee98ce10", 258750),
        "tableB.csv": ("7b326562b0586de810f458b86b3375849c05d061", 2502281),
        "train.csv": ("25301d1e7b8cb9948184a7c364fa3b8a1c3c7daa", 73995),
        "valid.csv": ("7c69757914472f9f8b208b1b55092588ded1b977", 24701),
        "test.csv": ("8cb4217d10d7cbc7f02d6ec4c37d53138365f8e0", 24696),
    },
}
SPLITS = ("train_fit", "train_cal", "val_select", "test_blind")


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def verified_download(name: str, filename: str, target: Path) -> dict:
    target.parent.mkdir(parents=True, exist_ok=True)
    expected_oid, expected_size = FILES[name][filename]
    url = BASE.format(name=name, file=filename)
    request = urllib.request.Request(url, headers={"User-Agent": "gra2-stage1-repro/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        data = response.read()
    git_oid = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if len(data) != expected_size or git_oid != expected_oid:
        raise ValueError(f"hash/size mismatch for {name}/{filename}: {len(data)}, {git_oid}")
    target.write_bytes(data)
    return {"url": url, "size": len(data), "huggingface_git_blob_sha1": git_oid,
            "sha256": hashlib.sha256(data).hexdigest()}


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def payload(row):
    return " ".join(f"{k}: {str(v).strip()}" for k, v in row.items()
                    if str(v).strip() and k.lower() not in {"id", "_id"})


def stable_split(key: str, seed: int) -> str:
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    value = int.from_bytes(digest[:8], "big") / 2**64
    return SPLITS[0] if value < .60 else SPLITS[1] if value < .75 else SPLITS[2] if value < .90 else SPLITS[3]


def build(name: str, seed: int = 42) -> dict:
    raw = ROOT / "data" / "raw_public" / name.lower().replace("-", "_")
    hashes = {f: verified_download(name, f, raw / f) for f in FILES[name]}
    a_rows, b_rows = read_csv(raw / "tableA.csv"), read_csv(raw / "tableB.csv")
    a = {str(r.get("id", r.get("_id"))): r for r in a_rows}
    b = {str(r.get("id", r.get("_id"))): r for r in b_rows}
    source_pairs = [r for f in ("train.csv", "valid.csv", "test.csv") for r in read_csv(raw / f)]
    uf = UnionFind()
    for row in source_pairs:
        if str(row.get("label", row.get("gold", "0"))).strip() in {"1", "true", "True"}:
            uf.union("L:" + str(row["ltable_id"]), "R:" + str(row["rtable_id"]))
    owner = {}
    for node in sorted(uf.parent):
        root = uf.find(node)
        owner[node] = stable_split("component:" + root, seed)
    all_ids = [("L:" + x) for x in a] + [("R:" + x) for x in b]
    for node in all_ids:
        if node not in owner:
            owner[node] = stable_split("singleton:" + node, seed)
    split_rows = {s: [] for s in SPLITS}
    discarded = 0
    for row in source_pairs:
        lid, rid = str(row["ltable_id"]), str(row["rtable_id"])
        ls, rs = owner["L:" + lid], owner["R:" + rid]
        if ls != rs:
            discarded += 1
            continue
        label = str(row.get("label", row.get("gold", "0"))).strip().lower()
        label = "1" if label in {"1", "true"} else "0"
        split_rows[ls].append({"left_id": lid, "right_id": rid, "label": label})
    out = ROOT / "data" / ("abt_buy_entity_disjoint" if name == "Abt-Buy" else "walmart_amazon_entity_disjoint")
    out.mkdir(parents=True, exist_ok=True)
    # Preserve the complete official tables for true all-table retrieval.
    for side, table in (("left", a), ("right", b)):
        with (out / f"{side}.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["id", "payload"])
            writer.writeheader()
            for ident in sorted(table):
                writer.writerow({"id": ident, "payload": payload(table[ident])})
    members = {}
    split_hashes = {}
    for split, rows in split_rows.items():
        path = out / f"{split}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["left_id", "right_id", "label"])
            writer.writeheader()
            writer.writerows(rows)
        members[split] = {"left_ids": sorted({r["left_id"] for r in rows}),
                          "right_ids": sorted({r["right_id"] for r in rows})}
        split_hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    overlaps = {}
    for i, x in enumerate(SPLITS):
        for y in SPLITS[i + 1:]:
            overlaps[f"{x}/{y}"] = {
                "left_intersection": len(set(members[x]["left_ids"]) & set(members[y]["left_ids"])),
                "right_intersection": len(set(members[x]["right_ids"]) & set(members[y]["right_ids"])),
            }
    if any(v["left_intersection"] or v["right_intersection"] for v in overlaps.values()):
        raise AssertionError(f"entity overlap in {name}: {overlaps}")
    positive_pairs = sorted({(str(r["ltable_id"]), str(r["rtable_id"]))
                             for r in source_pairs
                             if str(r.get("label", r.get("gold", "0"))).strip().lower()
                             in {"1", "true"}})
    with (out / "full_positive_pairs.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["left_id", "right_id"])
        writer.writeheader()
        writer.writerows({"left_id": a_id, "right_id": b_id} for a_id, b_id in positive_pairs)
    manifest = {
        "dataset": name, "source": "Hugging Face matchbench", "source_revision": "main",
        "source_file_hashes": hashes, "source_splits_combined": ["train", "valid", "test"],
        "blind_protocol": "new strict entity-disjoint split generated from public source pairs before any test_blind scoring",
        "split_policy": "positive bipartite connected components assigned 60/15/15/10 by stable SHA-256; negative rows retained only when endpoint owners agree",
        "seed": seed, "discarded_cross_component_split_rows": discarded,
        "pair_rows": {s: len(split_rows[s]) for s in SPLITS},
        "positive_pairs": {s: sum(r["label"] == "1" for r in split_rows[s]) for s in SPLITS},
        "full_table_rows": {"left": len(a), "right": len(b)},
        "full_positive_pairs": len(positive_pairs),
        "retrieval_protocol": "test left entities query every row in the complete official tableB; unlisted pairs are negatives under closed-world ER",
        "overlap_checks": overlaps, "split_sha256": split_hashes,
    }
    (out / "split_members.json").write_text(json.dumps(members, indent=2), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    print(json.dumps({name: build(name) for name in FILES}, indent=2))

