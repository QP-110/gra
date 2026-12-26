"""Zero-API Phase 2 calibrator ablations on frozen Oxford-IIIT Pet vectors."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_join_v2 import apply_calibrator, train_calibrator  # noqa: E402

SEEDS = [11, 29, 47, 83, 101]
TOP_KS = [1, 3, 5, 10, 20]
LAMBDA_GRID = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]
DATA_DIR = ROOT / "data" / "pet_join"
CACHE_DIR = ROOT / "data" / "cache_emb"


def load_side(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [row["id"].strip() for row in csv.DictReader(stream)]


def load_pos(path: Path) -> set[tuple[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return {(r["left_id"].strip(), r["right_id"].strip()) for r in csv.DictReader(stream) if r["label"].strip() == "1"}


def local_pairs(pairs, left_lookup, right_lookup):
    return {
        (left_lookup[a], right_lookup[b])
        for a, b in pairs
        if a in left_lookup and b in right_lookup
    }


def recall_at_k(left: np.ndarray, right: np.ndarray, positives: set[tuple[int, int]], k: int) -> float:
    similarity = left @ right.T
    retrieved = set()
    for idx in range(similarity.shape[0]):
        order = np.argsort(-similarity[idx], kind="mergesort")[: min(k, similarity.shape[1])]
        retrieved.update((idx, int(j)) for j in order)
    return float(len(retrieved & positives) / max(1, len(positives)))


def drift(raw_left, raw_right, cal_left, cal_right) -> dict[str, float]:
    values = 1.0 - np.concatenate([np.sum(raw_left * cal_left, axis=1), np.sum(raw_right * cal_right, axis=1)])
    return {
        "mean_cosine_displacement": float(np.mean(values)),
        "max_cosine_displacement": float(np.max(values)),
    }


def aggregate(records, path):
    out = {}
    for key in sorted({k for item in records for k in item if k != "seed"}):
        out[key] = {
            "recall": {
                "mean": {str(k): float(np.mean([x[key]["recall"][str(k)] for x in records])) for k in TOP_KS},
                "sample_std": {str(k): float(np.std([x[key]["recall"][str(k)] for x in records], ddof=1)) for k in TOP_KS},
            },
            "drift": {
                metric: {
                    "mean": float(np.mean([x[key]["drift"][metric] for x in records])),
                    "sample_std": float(np.std([x[key]["drift"][metric] for x in records], ddof=1)),
                }
                for metric in ("mean_cosine_displacement", "max_cosine_displacement")
            },
        }
    return out


def run_config(config, raw_a, raw_b, ids_a, ids_b, members, fit_pos, cal_pos, val_pos, seed):
    id2a, id2b = {v: i for i, v in enumerate(ids_a)}, {v: i for i, v in enumerate(ids_b)}
    fit_left = [id2a[x] for x in members["train_fit"]["left_ids"]]
    fit_right = [id2b[x] for x in members["train_fit"]["right_ids"]]
    cal_left = [id2a[x] for x in members["train_cal"]["left_ids"]]
    cal_right = [id2b[x] for x in members["train_cal"]["right_ids"]]
    val_left = [id2a[x] for x in members["val_select"]["left_ids"]]
    val_right = [id2b[x] for x in members["val_select"]["right_ids"]]
    fit_pairs_global = {(id2a[a], id2b[b]) for a, b in fit_pos}
    cal_pairs = local_pairs(cal_pos, {x: i for i, x in enumerate(members["train_cal"]["left_ids"])}, {x: i for i, x in enumerate(members["train_cal"]["right_ids"])})
    val_pairs = local_pairs(val_pos, {x: i for i, x in enumerate(members["val_select"]["left_ids"])}, {x: i for i, x in enumerate(members["val_select"]["right_ids"])})
    if config["pool"] == "inductive":
        train_a, train_b = raw_a[fit_left], raw_b[fit_right]
        fit_pairs = local_pairs(fit_pos, {x: i for i, x in enumerate(members["train_fit"]["left_ids"])}, {x: i for i, x in enumerate(members["train_fit"]["right_ids"])})
        pool_kwargs = {"negative_pool_left": train_a, "negative_pool_right": train_b, "negative_pool_pos_pairs": fit_pairs}
    else:
        train_a, train_b, fit_pairs = raw_a, raw_b, fit_pairs_global
        pool_kwargs = {"inductive_negative_pool": False}
    model, audit = train_calibrator(
        train_a, train_b, fit_pairs, hidden_dim=64, top_m_neg=24, epochs=30, batch_size=128,
        lr=3e-4, weight_decay=5e-2, temperature=0.12, lambda_reg=config["lambda_reg"], dropout=0.3,
        monitor_emb_left=raw_a[cal_left], monitor_emb_right=raw_b[cal_right], monitor_pos_pairs=cal_pairs,
        early_stopping_patience=5, dynamic_negatives=config["dynamic"], early_stopping=config["early_stop"],
        use_residual=config["residual"], fn_debiased=config["fn_debiased"], seed=seed, **pool_kwargs,
    )
    cal_a, cal_b = apply_calibrator(model, raw_a), apply_calibrator(model, raw_b)
    return {
        "seed": seed,
        "recall": {str(k): recall_at_k(cal_a[val_left], cal_b[val_right], val_pairs, k) for k in TOP_KS},
        "drift": drift(raw_a[val_left], raw_b[val_right], cal_a[val_left], cal_b[val_right]),
        "audit": audit,
    }


def write_summary(path: Path, protocol: dict, configs: dict, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=False)
    summary = {"protocol": protocol, "configs": configs, "per_seed": records, "aggregates": aggregate(records, path)}
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {path}")


def run_inductive_confirmation(raw_a, raw_b, ids_a, ids_b, members, fit_pos, cal_pos, config_name, config):
    id2a, id2b = {v: i for i, v in enumerate(ids_a)}, {v: i for i, v in enumerate(ids_b)}
    fit_names_a, fit_names_b = members["train_fit"]["left_ids"], members["train_fit"]["right_ids"]
    cal_names_a, cal_names_b = members["train_cal"]["left_ids"], members["train_cal"]["right_ids"]
    fit_left, fit_right = [id2a[x] for x in fit_names_a], [id2b[x] for x in fit_names_b]
    cal_left, cal_right = [id2a[x] for x in cal_names_a], [id2b[x] for x in cal_names_b]
    fit_pairs = local_pairs(fit_pos, {x: i for i, x in enumerate(fit_names_a)}, {x: i for i, x in enumerate(fit_names_b)})
    cal_pairs = local_pairs(cal_pos, {x: i for i, x in enumerate(cal_names_a)}, {x: i for i, x in enumerate(cal_names_b)})
    model, audit = train_calibrator(
        raw_a[fit_left], raw_b[fit_right], fit_pairs, hidden_dim=64, top_m_neg=24, epochs=30,
        batch_size=128, lr=3e-4, weight_decay=5e-2, temperature=0.12, lambda_reg=config["lambda_reg"], dropout=0.3,
        monitor_emb_left=raw_a[cal_left], monitor_emb_right=raw_b[cal_right], monitor_pos_pairs=cal_pairs,
        dynamic_negatives=config["dynamic"], early_stopping=config["early_stop"], use_residual=config["residual"],
        fn_debiased=config["fn_debiased"],
        negative_pool_left=raw_a[fit_left], negative_pool_right=raw_b[fit_right], negative_pool_pos_pairs=fit_pairs,
        seed=11,
    )
    cal_a, cal_b = apply_calibrator(model, raw_a), apply_calibrator(model, raw_b)
    test_left = [id2a[x] for x in members["test_blind"]["left_ids"]]
    test_right = [id2b[x] for x in members["test_blind"]["right_ids"]]
    sim = cal_a[test_left] @ cal_b[test_right].T
    prediction_dir = ROOT / "results_v2" / "phase2_pet_inductive_confirm"
    prediction_dir.mkdir(parents=True, exist_ok=False)
    prediction_path = prediction_dir / "predictions.jsonl"
    with prediction_path.open("w", encoding="utf-8", newline="\n") as stream:
        for i, left_idx in enumerate(test_left):
            order = np.argsort(-sim[i], kind="mergesort")[:20]
            for rank, local_j in enumerate(order):
                stream.write(json.dumps({"left_id": ids_a[left_idx], "right_id": ids_b[test_right[int(local_j)]], "rank": rank + 1, "score": float(sim[i, int(local_j)])}, ensure_ascii=False) + "\n")
    import hashlib
    prediction_sha256 = hashlib.sha256(prediction_path.read_bytes()).hexdigest()
    # The blind labels are opened exactly once, after the prediction hash exists.
    test_truth = load_pos(DATA_DIR / "test_blind.csv")
    test_pairs = {(ids_a[test_left[i]], ids_b[test_right[int(j)]]) for i in range(len(test_left)) for j in np.argsort(-sim[i], kind="mergesort")[:20]}
    recalls = {}
    for k in TOP_KS:
        pairs_k = {(ids_a[test_left[i]], ids_b[test_right[int(j)]]) for i in range(len(test_left)) for j in np.argsort(-sim[i], kind="mergesort")[:k]}
        recalls[str(k)] = float(len(pairs_k & test_truth) / max(1, len(test_truth)))
    summary = {"protocol": {"dataset": "oxford_iiit_pet", "eval_split": "test_blind", "selected_single_factor_config": config_name, "inductive_pool_only": True, "api_calls": 0, "test_blind_csv_open_count": 1, "prediction_sha256": prediction_sha256}, "calibrator_audit": audit, "predictions_jsonl": str(prediction_path.relative_to(ROOT)), "candidate_recall": recalls, "prediction_count": len(test_pairs)}
    (prediction_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {prediction_dir / 'summary.json'}")


def main():
    members = json.loads((DATA_DIR / "split_members.json").read_text(encoding="utf-8"))
    ids_a, ids_b = load_side(DATA_DIR / "left.csv"), load_side(DATA_DIR / "right.csv")
    fit_pos, cal_pos, val_pos = (load_pos(DATA_DIR / f"{name}.csv") for name in ("train_fit", "train_cal", "val_select"))
    raw_a = np.load(CACHE_DIR / "image_be05f62ef5db3849.npy")
    raw_b = np.load(CACHE_DIR / "image_75f098aba1adccd4.npy")
    base = {"residual": True, "dynamic": True, "early_stop": True, "pool": "inductive", "fn_debiased": False, "lambda_reg": 0.5}
    configs = {
        "baseline": dict(base),
        "mlp_no_residual": {**base, "residual": False},
        "fixed_negatives": {**base, "dynamic": False},
        "no_early_stopping": {**base, "early_stop": False},
        "transductive_pool": {**base, "pool": "transductive"},
        "fn_debiased_infonce": {**base, "fn_debiased": True},
        "no_anchor": {**base, "lambda_reg": 0.0},
    }
    ablation_records = []
    for seed in SEEDS:
        row = {"seed": seed}
        for name, config in configs.items():
            row[name] = run_config(config, raw_a, raw_b, ids_a, ids_b, members, fit_pos, cal_pos, val_pos, seed)
            print(f"[ablation] seed={seed} config={name}")
        ablation_records.append(row)
    ablation_path = ROOT / "results_v2" / "phase2_calibrator_ablation" / "summary.json"
    ablation_path.parent.mkdir(parents=True, exist_ok=False)
    ablation_path.write_text(json.dumps({"protocol": {"dataset": "oxford_iiit_pet", "seeds": SEEDS, "epochs": 12, "api_calls": 0, "vectors_source": "frozen CLIP cache only"}, "configs": configs, "per_seed": ablation_records, "aggregates": {name: aggregate([{ "seed": r["seed"], name: r[name]} for r in ablation_records], ablation_path)[name] for name in configs}}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {ablation_path}")

    sensitivity_records = []
    for seed in SEEDS:
        row = {"seed": seed}
        for lam in LAMBDA_GRID:
            config = {**base, "lambda_reg": lam}
            row[str(lam)] = run_config(config, raw_a, raw_b, ids_a, ids_b, members, fit_pos, cal_pos, val_pos, seed)
            print(f"[sensitivity] seed={seed} lambda={lam}")
        sensitivity_records.append(row)
    sens_path = ROOT / "results_v2" / "phase2_calibrator_sensitivity" / "summary.json"
    sens_path.parent.mkdir(parents=True, exist_ok=False)
    sens_aggs = {}
    for lam in LAMBDA_GRID:
        key = str(lam)
        vals = [r[key] for r in sensitivity_records]
        sens_aggs[key] = {"recall": {"R@10": {"mean": float(np.mean([v["recall"]["10"] for v in vals])), "sample_std": float(np.std([v["recall"]["10"] for v in vals], ddof=1))}, "R@20": {"mean": float(np.mean([v["recall"]["20"] for v in vals])), "sample_std": float(np.std([v["recall"]["20"] for v in vals], ddof=1))}}, "drift": {m: {"mean": float(np.mean([v["drift"][m] for v in vals])), "sample_std": float(np.std([v["drift"][m] for v in vals], ddof=1))} for m in ("mean_cosine_displacement", "max_cosine_displacement")}}
    sens_path.write_text(json.dumps({"protocol": {"dataset": "oxford_iiit_pet", "seeds": SEEDS, "lambda_reg": LAMBDA_GRID, "api_calls": 0}, "per_seed": sensitivity_records, "aggregates": sens_aggs}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] wrote {sens_path}")
    best_name = max(configs, key=lambda name: np.mean([row[name]["recall"]["10"] for row in ablation_records]))
    run_inductive_confirmation(raw_a, raw_b, ids_a, ids_b, members, fit_pos, cal_pos, best_name, configs[best_name])


if __name__ == "__main__":
    main()
