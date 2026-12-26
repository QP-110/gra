"""Zero-shot and train_fit-finetuned MiniLM Cross-Encoder baseline (offline)."""
from __future__ import annotations

import csv
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from sentence_transformers import CrossEncoder, InputExample
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_join_v2.protocol_v3 import (freeze_prediction_batch_then_score,
    freeze_full_table_predictions_then_score)
from spatial_join_v2.calibrator_v2 import generate_candidates
from run_stage1_v3_risk import (load_data, split_objects, SEEDS as REQUIRED_SEEDS,
    DATASETS as ALL_DATASETS, FULL_TABLE_DATASETS)

MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MAX_LENGTH = 128
BATCH_SIZE = 64
DATASETS = ["dblp_acm_entity_disjoint", "abt_buy_entity_disjoint", "walmart_amazon_entity_disjoint", "paws_join"]
SEEDS = [11, 29, 47]


def rows(p):
    with Path(p).open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def texts(dataset):
    d = ROOT / "data" / "v3" / dataset
    left = {x["id"]: x["payload"] for x in rows(d / "left.csv")}
    right = {x["id"]: x["payload"] for x in rows(d / "right.csv")}
    return d, left, right


def to_pairs(data, left, right):
    return [(left[r["left_id"]], right[r["right_id"]]) for r in data]


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


def best_threshold(probs, labels):
    best = (-1.0, .5)
    for t in np.linspace(.01, .99, 99):
        pred = np.asarray(probs) >= t
        f = f1_score(labels, pred, zero_division=0)
        if f > best[0]:
            best = (float(f), float(t))
    return best[1]


def metric(labels, pred):
    return {"f1": float(f1_score(labels, pred, zero_division=0)),
            "precision": float(precision_score(labels, pred, zero_division=0)),
            "recall": float(recall_score(labels, pred, zero_division=0))}


def main():
    root = ROOT / "results_v3" / "cross_encoder"
    root.mkdir(parents=True, exist_ok=True)
    all_summaries = {}
    for ds in DATASETS:
        d, left, right = texts(ds)
        fit_rows, val_rows = rows(d / "train_fit.csv"), rows(d / "val_select.csv")
        fit_x, fit_y = to_pairs(fit_rows, left, right), np.asarray([int(x["label"]) for x in fit_rows])
        val_x, val_y = to_pairs(val_rows, left, right), np.asarray([int(x["label"]) for x in val_rows])
        per_seed = []
        for seed in SEEDS:
            zero = CrossEncoder(MODEL, num_labels=1, max_length=MAX_LENGTH, device="cpu")
            zero_val_logits = zero.predict(val_x, batch_size=BATCH_SIZE, show_progress_bar=False,
                                           activation_fn=torch.nn.Identity())
            zero_val_probs = sigmoid(np.asarray(zero_val_logits).reshape(-1))
            zero_tau = best_threshold(zero_val_probs, val_y)

            tuned = CrossEncoder(MODEL, num_labels=1, max_length=MAX_LENGTH, device="cpu")
            examples = [InputExample(texts=pair, label=float(label))
                        for pair, label in zip(fit_x, fit_y)]
            loader = DataLoader(examples, shuffle=True, batch_size=BATCH_SIZE, generator=torch.Generator().manual_seed(seed))
            t0 = time.perf_counter()
            best_state, best_f, best_tau, best_epoch, stale = None, -1.0, .5, 0, 0
            val_history = []
            for epoch in range(1, 4):
                tuned.fit(train_dataloader=loader, epochs=1, warmup_steps=0, show_progress_bar=False,
                          optimizer_params={"lr": 2e-5}, use_amp=False)
                epoch_probs = sigmoid(np.asarray(tuned.predict(val_x, batch_size=BATCH_SIZE,
                    show_progress_bar=False, activation_fn=torch.nn.Identity())).reshape(-1))
                epoch_tau = best_threshold(epoch_probs, val_y)
                epoch_f = f1_score(val_y, epoch_probs >= epoch_tau, zero_division=0)
                val_history.append(float(epoch_f))
                if epoch_f > best_f:
                    best_f, best_tau, best_epoch = float(epoch_f), epoch_tau, epoch
                    best_state = copy.deepcopy(tuned.model.state_dict())
                    stale = 0
                else:
                    stale += 1
                if stale >= 2:
                    break
            tuned.model.load_state_dict(best_state)
            train_s = time.perf_counter() - t0
            tuned_tau = best_tau
            # Candidate inference uses only unlabelled test object members and
            # frozen vectors. No test_blind.csv is opened before hashes exist.
            _, sides, ids, raw_l, raw_r, members, _, split_audit = load_data(ds, "text")
            test = split_objects("test_blind", ids, sides, raw_l, raw_r, members)
            if ds in FULL_TABLE_DATASETS:
                test = (test[0], ids["right"], test[2], raw_r, test[4],
                        [r["payload"] for r in sides["right"]], test[6],
                        {ident: i for i, ident in enumerate(ids["right"])})
            cands = generate_candidates(test[2], test[3], test[2], test[3], 20, 2.0, False)
            test_pairs = [(test[4][c.left_idx], test[5][c.right_idx]) for c in cands]
            infer_start = time.perf_counter()
            z_probs = sigmoid(np.asarray(zero.predict(test_pairs, batch_size=BATCH_SIZE, show_progress_bar=False,
                                                      activation_fn=torch.nn.Identity())).reshape(-1))
            t_probs = sigmoid(np.asarray(tuned.predict(test_pairs, batch_size=BATCH_SIZE, show_progress_bar=False,
                                                       activation_fn=torch.nn.Identity())).reshape(-1))
            infer_s = time.perf_counter() - infer_start
            batches = {}
            for method, probs, tau in (("zero_shot", z_probs, zero_tau), ("finetuned", t_probs, tuned_tau)):
                out = root / ds / f"seed_{seed}" / f"{method}.jsonl"
                batches[str(out)] = [{"left_id": test[0][c.left_idx], "right_id": test[1][c.right_idx],
                                      "probability": float(p), "predicted_match": bool(p >= tau),
                                      "threshold": float(tau), "rank": c.rank, "model": MODEL,
                                      "finetuned": method == "finetuned"}
                                     for c, p in zip(cands, probs)]
            if ds in FULL_TABLE_DATASETS:
                scored, hashes = freeze_full_table_predictions_then_score(
                    batches, d / "full_positive_pairs.csv", test[0], test[1], top_ks=(5, 10, 20), test_blind_csv=d / "test_blind.csv")
            else:
                scored, hashes = freeze_prediction_batch_then_score(batches, d / "test_blind.csv")
            this = {}
            for path, records in scored.items():
                if ds in FULL_TABLE_DATASETS:
                    this[Path(path).stem] = {"f1": records["f1_mock_review_oracle"],
                        "precision": records["precision_mock_review_oracle"],
                        "recall": records["recall_mock_review_oracle"],
                        "candidate_recall_at_5": records["candidate_recall_at_k"]["5"],
                        "candidate_recall_at_10": records["candidate_recall_at_k"]["10"],
                        "candidate_recall_at_20": records["candidate_recall_at_k"]["20"],
                        "candidate_recall_at_20_alias": records["candidate_recall_at_k"]["20"],
                        "prediction_sha256": hashes[path], "candidate_pairs_scored": records["topk_predictions"]}
                else:
                    y = np.asarray([x["label"] for x in records], dtype=int)
                    pred = np.asarray([bool(x.get("predicted_match", False)) for x in records], dtype=bool)
                    candidate = [x for x in records if x.get("rank") is not None]
                    positives = [x for x in records if x["label"] == 1]
                    recall_at20 = sum(x.get("rank") is not None and x["rank"] < 20 for x in positives) / max(1, len(positives))
                    this[Path(path).stem] = {**metric(y, pred), "candidate_recall_at_20": recall_at20,
                                             "prediction_sha256": hashes[path], "candidate_pairs_scored": len(candidate)}
            per_seed.append({"seed": seed, "train_fit_rows": len(fit_rows), "val_select_rows": len(val_rows),
                             "fine_tune_epochs": best_epoch, "fine_tune_epochs_max": 3,
                             "fine_tune_rows": len(examples), "fine_tune_seconds": train_s,
                             "val_f1_history": val_history, "inference_seconds": infer_s,
                             "inference_ms_per_candidate": infer_s * 1000 / max(1, len(test_pairs)),
                             "thresholds": {"zero_shot": zero_tau, "finetuned": tuned_tau},
                             "metrics": this, "protocol": split_audit})
            print(f"crossencoder {ds} seed={seed} complete", flush=True)
        metrics_agg = {}
        for method in ("zero_shot", "finetuned"):
            metrics_agg[method] = {}
            for field in ("f1", "precision", "recall", "candidate_recall_at_20"):
                vals = [x["metrics"][method][field] for x in per_seed]
                metrics_agg[method][field] = {"mean": float(np.mean(vals)), "sample_std": float(np.std(vals, ddof=1))}
        all_summaries[ds] = {"protocol": {"dataset_split": "data/v3 with entity-disjoint four splits",
            "train": "train_fit only", "threshold_selection": "val_select only",
            "test_blind": "candidate JSONL SHA-256 written before single label read",
            "candidate_top_k": 20, "epochs_max": 3, "seeds": SEEDS, "n_seeds": len(SEEDS), "remote_api_calls": 0,
            "model": MODEL, "max_length": MAX_LENGTH, "batch_size": BATCH_SIZE,
            "fine_tune_protocol": "all train_fit positive and negative rows; max 3 epochs; val_select threshold/F1 early stopping with patience 2; AdamW learning rate 2e-5"}, "per_seed": per_seed, "mean_sample_std": metrics_agg}
        (root / ds / "summary.json").parent.mkdir(parents=True, exist_ok=True)
        (root / ds / "summary.json").write_text(json.dumps(all_summaries[ds], indent=2), encoding="utf-8")
    (root / "summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

