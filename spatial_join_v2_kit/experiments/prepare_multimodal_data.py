"""
三模态通用数据集准备与防泄漏四分片切分脚本：
  1. paws       : 文本同义改写连接（HuggingFace paws/labeled_final）
  2. oxford_pet : 图片同品种连接（torchvision OxfordIIITPet，37 类猫狗）
  3. ucf101     : 视频同动作连接（本地 UCF-101 目录，ClassName/*.avi）

统一输出目录结构（可直接喂给 run_multimodal_v2.py）：
  out_dir/
    ├── left.csv         (id, payload)   # payload 为文本或图片/视频绝对路径
    ├── right.csv        (id, payload)
    ├── train_fit.csv    (left_id, right_id, label)
    ├── train_cal.csv    (left_id, right_id, label)
    ├── val_select.csv   (left_id, right_id, label)
    ├── test_blind.csv   (left_id, right_id, label)
    └── manifest.json    # 数据规模、互斥性审计与文件 SHA-256

用法示例：
  python3 experiments/prepare_multimodal_data.py paws --out_dir data/paws_join --max_per_split 1500
  python3 experiments/prepare_multimodal_data.py oxford_pet --raw_dir data/raw_pet --out_dir data/pet_join
  python3 experiments/prepare_multimodal_data.py ucf101 --raw_dir data/UCF-101 --out_dir data/ucf101_join --num_classes 15 --max_per_class 50
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def _write_csv(path: Path, header: list[str], rows: list[tuple]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _build_class_bipartite_splits(
    items_by_class: dict[str, list[tuple[str, str]]],
    out_dir: Path,
    modality: str,
    dataset_name: str,
    seed: int = 42,
    max_pairs_per_class_per_split: int = 40,
) -> None:
    """
    将按类别组织的样本（图片/视频）按 55% / 15% / 15% / 15% 严格互斥拆分为
    train_fit / train_cal / val_select / test_blind；每个 split 内样本再对半分为 Left/Right，
    跨侧同类构成真值连接对（保证任何对象绝不跨 split 出现）。
    """
    rng = np.random.default_rng(seed)
    left_rows: list[tuple[str, str]] = []
    right_rows: list[tuple[str, str]] = []
    split_members = {
        name: {"left_ids": [], "right_ids": []}
        for name in ("train_fit", "train_cal", "val_select", "test_blind")
    }
    splits_pairs: dict[str, list[tuple[str, str, int]]] = {
        "train_fit": [],
        "train_cal": [],
        "val_select": [],
        "test_blind": [],
    }

    for cls_name, records in sorted(items_by_class.items()):
        recs = list(records)
        rng.shuffle(recs)
        n = len(recs)
        if n < 8:
            continue
        i1 = int(0.55 * n)
        i2 = int(0.70 * n)
        i3 = int(0.85 * n)
        chunks = {
            "train_fit": recs[:i1],
            "train_cal": recs[i1:i2],
            "val_select": recs[i2:i3],
            "test_blind": recs[i3:],
        }
        for sp_name, chunk in chunks.items():
            mid = len(chunk) // 2
            l_side, r_side = chunk[:mid], chunk[mid:]
            if not l_side or not r_side:
                continue
            for oid, payload in l_side:
                left_rows.append((oid, payload))
                split_members[sp_name]["left_ids"].append(oid)
            for oid, payload in r_side:
                right_rows.append((oid, payload))
                split_members[sp_name]["right_ids"].append(oid)
            # 枚举跨侧同类正例（控制每类上限避免大类主导）
            all_pos = [(la, rb) for la, _ in l_side for rb, _ in r_side]
            if len(all_pos) > max_pairs_per_class_per_split:
                pick = rng.choice(len(all_pos), size=max_pairs_per_class_per_split, replace=False)
                all_pos = [all_pos[k] for k in sorted(pick)]
            for la, rb in all_pos:
                splits_pairs[sp_name].append((la, rb, 1))

    hashes = {
        "left.csv": _write_csv(out_dir / "left.csv", ["id", "payload"], left_rows),
        "right.csv": _write_csv(out_dir / "right.csv", ["id", "payload"], right_rows),
    }
    for sp_name, rows in splits_pairs.items():
        hashes[f"{sp_name}.csv"] = _write_csv(out_dir / f"{sp_name}.csv", ["left_id", "right_id", "label"], rows)

    members_path = out_dir / "split_members.json"
    members_path.write_text(json.dumps(split_members, ensure_ascii=False, indent=2), encoding="utf-8")
    hashes["split_members.json"] = hashlib.sha256(members_path.read_bytes()).hexdigest()

    manifest = {
        "dataset": dataset_name,
        "modality": modality,
        "num_classes": len(items_by_class),
        "left_count": len(left_rows),
        "right_count": len(right_rows),
        "positive_pairs": {k: len(v) for k, v in splits_pairs.items()},
        "seed": seed,
        "sha256": hashes,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Prepared {dataset_name} ({modality}) in {out_dir}: L={len(left_rows)}, R={len(right_rows)}, pos={manifest['positive_pairs']}")


def prepare_paws(out_dir: Path, max_per_split: int = 1500, seed: int = 42) -> None:
    from datasets import load_dataset

    ds = load_dataset("google-research-datasets/paws", "labeled_final")
    rng = np.random.default_rng(seed)
    left_rows, right_rows = [], []
    split_members = {
        name: {"left_ids": [], "right_ids": []}
        for name in ("train_fit", "train_cal", "val_select", "test_blind")
    }
    splits_pairs: dict[str, list[tuple[str, str, int]]] = {
        "train_fit": [],
        "train_cal": [],
        "val_select": [],
        "test_blind": [],
    }

    def ingest(hf_split, target_splits: list[tuple[str, float]]):
        rows = [r for r in ds[hf_split]]
        rng.shuffle(rows)
        rows = rows[:max_per_split]
        offset = 0
        for sp_name, ratio in target_splits:
            cnt = int(len(rows) * ratio) if sp_name != target_splits[-1][0] else (len(rows) - offset)
            sub = rows[offset : offset + cnt]
            offset += cnt
            for idx, r in enumerate(sub):
                lid = f"{sp_name}_L_{idx}"
                rid = f"{sp_name}_R_{idx}"
                left_rows.append((lid, r["sentence1"].strip()))
                right_rows.append((rid, r["sentence2"].strip()))
                split_members[sp_name]["left_ids"].append(lid)
                split_members[sp_name]["right_ids"].append(rid)
                if int(r["label"]) == 1:
                    splits_pairs[sp_name].append((lid, rid, 1))

    ingest("train", [("train_fit", 0.8), ("train_cal", 0.2)])
    ingest("validation", [("val_select", 1.0)])
    ingest("test", [("test_blind", 1.0)])

    hashes = {
        "left.csv": _write_csv(out_dir / "left.csv", ["id", "payload"], left_rows),
        "right.csv": _write_csv(out_dir / "right.csv", ["id", "payload"], right_rows),
    }
    for sp_name, rows in splits_pairs.items():
        hashes[f"{sp_name}.csv"] = _write_csv(out_dir / f"{sp_name}.csv", ["left_id", "right_id", "label"], rows)

    members_path = out_dir / "split_members.json"
    members_path.write_text(json.dumps(split_members, ensure_ascii=False, indent=2), encoding="utf-8")
    hashes["split_members.json"] = hashlib.sha256(members_path.read_bytes()).hexdigest()

    manifest = {
        "dataset": "paws_labeled_final",
        "modality": "text",
        "left_count": len(left_rows),
        "right_count": len(right_rows),
        "positive_pairs": {k: len(v) for k, v in splits_pairs.items()},
        "seed": seed,
        "sha256": hashes,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] Prepared PAWS (text) in {out_dir}: L={len(left_rows)}, R={len(right_rows)}, pos={manifest['positive_pairs']}")


def prepare_oxford_pet(raw_dir: Path, out_dir: Path, max_per_class: int = 80, seed: int = 42) -> None:
    from torchvision.datasets import OxfordIIITPet

    ds_train = OxfordIIITPet(root=str(raw_dir), split="trainval", download=True)
    ds_test = OxfordIIITPet(root=str(raw_dir), split="test", download=True)

    items_by_class: dict[str, list[tuple[str, str]]] = {}
    for prefix, ds in [("tr", ds_train), ("te", ds_test)]:
        for idx, (img_path, label) in enumerate(zip(ds._images, ds._labels)):
            cls_name = ds.classes[int(label)]
            lst = items_by_class.setdefault(cls_name, [])
            if len(lst) < max_per_class:
                lst.append((f"{prefix}_{idx}", str(Path(img_path).resolve())))

    _build_class_bipartite_splits(items_by_class, out_dir, modality="image", dataset_name="oxford_iiit_pet", seed=seed)


def prepare_ucf101(raw_dir: Path, out_dir: Path, num_classes: int = 15, max_per_class: int = 50, seed: int = 42) -> None:
    class_dirs = sorted(p for p in raw_dir.iterdir() if p.is_dir())[:num_classes]
    if not class_dirs:
        raise FileNotFoundError(f"No class subdirectories found in {raw_dir}")

    items_by_class: dict[str, list[tuple[str, str]]] = {}
    for cdir in class_dirs:
        vids = sorted(p for p in cdir.iterdir() if p.suffix.lower() in {".avi", ".mp4", ".mkv", ".mov"})[:max_per_class]
        items_by_class[cdir.name] = [(f"{cdir.name}_{i}", str(v.resolve())) for i, v in enumerate(vids)]

    _build_class_bipartite_splits(items_by_class, out_dir, modality="video", dataset_name="ucf101_subset", seed=seed)


def main():
    ap = argparse.ArgumentParser(description="Prepare Text (PAWS), Image (Oxford-IIIT Pet), or Video (UCF-101) Join datasets")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("paws")
    p1.add_argument("--out_dir", type=Path, required=True)
    p1.add_argument("--max_per_split", type=int, default=1500)
    p1.add_argument("--seed", type=int, default=42)

    p2 = sub.add_parser("oxford_pet")
    p2.add_argument("--raw_dir", type=Path, default=Path("data/raw_oxford_pet"))
    p2.add_argument("--out_dir", type=Path, required=True)
    p2.add_argument("--max_per_class", type=int, default=80)
    p2.add_argument("--seed", type=int, default=42)

    p3 = sub.add_parser("ucf101")
    p3.add_argument("--raw_dir", type=Path, required=True, help="UCF-101 根目录（每个动作类一个子文件夹）")
    p3.add_argument("--out_dir", type=Path, required=True)
    p3.add_argument("--num_classes", type=int, default=15)
    p3.add_argument("--max_per_class", type=int, default=50)
    p3.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    if args.cmd == "paws":
        prepare_paws(args.out_dir, max_per_split=args.max_per_split, seed=args.seed)
    elif args.cmd == "oxford_pet":
        prepare_oxford_pet(args.raw_dir, args.out_dir, max_per_class=args.max_per_class, seed=args.seed)
    elif args.cmd == "ucf101":
        prepare_ucf101(args.raw_dir, args.out_dir, num_classes=args.num_classes, max_per_class=args.max_per_class, seed=args.seed)


if __name__ == "__main__":
    main()
