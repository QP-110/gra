"""Five-seed empirical versus simultaneous-UCB routing with Platt probabilities.

This experiment is fully offline. It fits the same frozen-encoder, residual
calibrator, GBDT and train_cal Platt pipeline on the three cached datasets, then
chooses thresholds from val_select only. Test predictions are locked to JSONL
before test_blind labels are opened. No pair-UDF/API result is needed for the
automatic-zone risk and ReviewRate comparison.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spatial_join_v2 import (  # noqa: E402
    apply_calibrator, build_pair_features, fit_calibrated_scorer,
    generate_candidates, select_dual_thresholds, select_dual_thresholds_ucb,
    train_calibrator,
)

SEEDS = [11, 29, 47, 83, 101]
ALPHAS = [0.01, 0.02, 0.05, 0.10, 0.15]
DELTAS = [0.10, 0.05, 0.01]
TOP_K = 5
GAP = 1.2
DATASETS = {
    "pet": {"dir": "pet_join", "left": "image_be05f62ef5db3849", "right": "image_75f098aba1adccd4", "modality": "image"},
    "dblp_acm": {"dir": "dblp_acm_join", "left": "text_7a78ff903ad88670", "right": "text_25f9b95d4e2c16de", "modality": "text"},
    "paws": {"dir": "paws_join", "left": "text_5c329bf4a0d2beae", "right": "text_f03cb5d390814d59", "modality": "text"},
}


def read_side(path):
    ids, values = [], []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            ids.append(r["id"].strip()); values.append(r["payload"].strip())
    return ids, values


def read_pos(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {(r["left_id"].strip(), r["right_id"].strip())
                for r in csv.DictReader(f) if r["label"].strip() == "1"}


def all_labels(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {(r["left_id"].strip(), r["right_id"].strip()): int(r["label"].strip())
                for r in csv.DictReader(f)}


def split_candidates(split, members, ids_a, ids_b, items_a, items_b, raw_a, raw_b,
                     cal_a, cal_b, modality):
    ix_a = {v: i for i, v in enumerate(ids_a)}; ix_b = {v: i for i, v in enumerate(ids_b)}
    la = [ix_a[v] for v in members[split]["left_ids"]]
    rb = [ix_b[v] for v in members[split]["right_ids"]]
    local = generate_candidates(raw_a[la], raw_b[rb], cal_a[la], cal_b[rb],
                                top_k=TOP_K, similarity_gap=GAP, use_calibrated=True)
    from spatial_join_v2.calibrator_v2 import CandidateRecord
    cands = [CandidateRecord(la[c.left_idx], rb[c.right_idx], c.rank, c.raw_cos,
                             c.cal_cos, c.cal_margin_to_top1) for c in local]
    X = build_pair_features(cands, items_a, items_b, modality=modality,
                            use_calibrated_features=True)
    return cands, X


def fit_one(name, cfg, seed):
    data = ROOT / "data" / cfg["dir"]
    members = json.loads((data / "split_members.json").read_text(encoding="utf-8"))
    ids_a, items_a = read_side(data / "left.csv"); ids_b, items_b = read_side(data / "right.csv")
    ia, ib = {v: i for i, v in enumerate(ids_a)}, {v: i for i, v in enumerate(ids_b)}
    raw_a = np.load(ROOT / "data/cache_emb" / f"{cfg['left']}.npy")
    raw_b = np.load(ROOT / "data/cache_emb" / f"{cfg['right']}.npy")
    train_pos = read_pos(data / "train_fit.csv"); cal_pos = read_pos(data / "train_cal.csv")
    val_pos = read_pos(data / "val_select.csv")
    fit_pairs = {(ia[a], ib[b]) for a, b in train_pos}
    cal_left_ids, cal_right_ids = members["train_cal"]["left_ids"], members["train_cal"]["right_ids"]
    cal_l = [ia[x] for x in cal_left_ids]; cal_r = [ib[x] for x in cal_right_ids]
    cal_li = {g: i for i, g in enumerate(cal_l)}; cal_ri = {g: i for i, g in enumerate(cal_r)}
    monitor_pairs = {(cal_li[ia[a]], cal_ri[ib[b]]) for a, b in cal_pos
                     if ia[a] in cal_li and ib[b] in cal_ri}
    model, cal_audit = train_calibrator(
        raw_a, raw_b, fit_pairs, seed=seed,
        monitor_emb_left=raw_a[cal_l], monitor_emb_right=raw_b[cal_r],
        monitor_pos_pairs=monitor_pairs,
        # Match main v2 historical protocol: the negative pool is the supplied
        # full unlabeled object population. Record this boundary in output.
        inductive_negative_pool=False,
    )
    cal_a, cal_b = apply_calibrator(model, raw_a), apply_calibrator(model, raw_b)
    c_fit, X_fit = split_candidates("train_fit", members, ids_a, ids_b, items_a, items_b,
                                    raw_a, raw_b, cal_a, cal_b, cfg["modality"])
    c_cal, X_cal = split_candidates("train_cal", members, ids_a, ids_b, items_a, items_b,
                                    raw_a, raw_b, cal_a, cal_b, cfg["modality"])
    c_val, X_val = split_candidates("val_select", members, ids_a, ids_b, items_a, items_b,
                                    raw_a, raw_b, cal_a, cal_b, cfg["modality"])
    y_fit = np.asarray([(ids_a[c.left_idx], ids_b[c.right_idx]) in train_pos for c in c_fit], dtype=np.int32)
    y_cal = np.asarray([(ids_a[c.left_idx], ids_b[c.right_idx]) in cal_pos for c in c_cal], dtype=np.int32)
    y_val = np.asarray([(ids_a[c.left_idx], ids_b[c.right_idx]) in val_pos for c in c_val], dtype=np.int32)
    _, platt = fit_calibrated_scorer(X_fit, y_fit, X_cal, y_cal, seed=seed)
    p_val = platt.predict_proba(X_val)[:, 1]
    c_test, X_test = split_candidates("test_blind", members, ids_a, ids_b, items_a, items_b,
                                      raw_a, raw_b, cal_a, cal_b, cfg["modality"])
    p_test = platt.predict_proba(X_test)[:, 1]
    # Candidate probability rows are generated and hashed before opening test labels.
    staged = [{"left_id": ids_a[c.left_idx], "right_id": ids_b[c.right_idx],
               "probability_platt": float(p), "rank": int(c.rank)} for c, p in zip(c_test, p_test)]
    return {"val_p": p_val, "val_y": y_val, "test_rows": staged,
            "audit": {"best_epoch": cal_audit.get("best_epoch"),
                      "negative_pool_mode": cal_audit.get("negative_pool_mode"),
                      "candidate_count_val": len(c_val), "candidate_count_test": len(c_test),
                      "platt_probability_source": "fit_calibrated_scorer(...).predict_proba(...), method=sigmoid"},
            "test_truth_path": data / "test_blind.csv"}


def test_risks(rows, labels, tau_l, tau_h):
    decisions = np.asarray(["review"] * len(rows), dtype=object)
    probs = np.asarray([r["probability_platt"] for r in rows])
    decisions[probs <= tau_l] = "reject"; decisions[probs >= tau_h] = "accept"
    y = np.asarray([labels.get((r["left_id"], r["right_id"]), 0) for r in rows], dtype=np.int8)
    acc, rej = decisions == "accept", decisions == "reject"
    # Risk denominators are the complete scored-candidate population. Candidate
    # coverage misses are reported separately, not counted as routing-zone errors.
    n_pos, n_neg = max(1, int(y.sum())), max(1, int(len(y)-y.sum()))
    return {"candidate_count": len(rows), "review_count": int((decisions == "review").sum()),
            "review_rate": float((decisions == "review").mean()),
            "auto_accept_count": int(acc.sum()), "auto_reject_count": int(rej.sum()),
            "auto_accept_fp": int(((y == 0) & acc).sum()),
            "auto_reject_fn": int(((y == 1) & rej).sum()),
            "accept_fpr": float(((y == 0) & acc).sum() / n_neg),
            "accept_fpr_among_accepts": float(((y == 0) & acc).sum() / max(1, acc.sum())),
            "reject_fnr": float(((y == 1) & rej).sum() / n_pos),
            "reject_for_among_rejects": float(((y == 1) & rej).sum() / max(1, rej.sum()))}


def summarize(values):
    keys = ("review_rate", "accept_fpr", "accept_fpr_among_accepts", "reject_fnr",
            "reject_for_among_rejects", "tau_l", "tau_h")
    out = {}
    for k in keys:
        x = np.asarray([v[k] for v in values], dtype=float)
        out[k] = {"mean": float(x.mean()), "sample_std": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                  "per_seed": x.tolist()}
    out["violations"] = int(sum(v["risk_violation"] for v in values))
    out["violation_rate"] = out["violations"] / len(values)
    out["per_seed_risk"] = values
    return out


def main():
    out_dir = ROOT / "results_v2/phase2_ucb_routing"; out_dir.mkdir(parents=True, exist_ok=True)
    summary = {"protocol": {
        "seeds": SEEDS, "alphas": ALPHAS, "deltas": DELTAS, "top_k": TOP_K,
        "api_calls": 0, "score_source": "natural-distribution sigmoid Platt calibrated probability",
        "risk_definitions": {"FNR": "FN_auto_reject / all positive scored candidates",
                             "FPR": "FP_auto_accept / all negative scored candidates",
                             "FOR": "FN_auto_reject / auto_reject_count, reported as separate diagnostic"},
        "UCB": "one-sided Clopper-Pearson, simultaneous Bonferroni delta_adj=delta/(2*|G|), G=unique grid points",
        "selection_split": "val_select", "evaluation_split": "test_blind",
    }, "datasets": {}}
    staged_all = {}
    for name, cfg in DATASETS.items():
        per_seed = []
        for seed in SEEDS:
            fitted = fit_one(name, cfg, seed)
            pred_path = out_dir / f"{name}_seed{seed}_blind_probabilities.jsonl"
            pred_path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in fitted["test_rows"]), encoding="utf-8")
            digest = hashlib.sha256(pred_path.read_bytes()).hexdigest()
            # Preserve the exact val_select scores and labels used for threshold
            # selection. This permits a later threshold-only audit without
            # refitting the encoder/calibrator or touching test labels.
            val_path = out_dir / f"{name}_seed{seed}_val_select_probabilities.jsonl"
            val_rows = [{"probability_platt": float(p), "label": int(y)}
                        for p, y in zip(fitted["val_p"], fitted["val_y"])]
            val_path.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n" for r in val_rows), encoding="utf-8")
            val_digest = hashlib.sha256(val_path.read_bytes()).hexdigest()
            per_seed.append({"seed": seed, "val_p": fitted["val_p"], "val_y": fitted["val_y"],
                             "rows": fitted["test_rows"],
                             "prediction_sha256": digest, "val_select_sha256": val_digest,
                             "val_select_path": val_path.name, "audit": fitted["audit"]})
        if len({x["prediction_sha256"] for x in per_seed}) != len(SEEDS):
            # Identical outputs are possible in principle, but this catches
            # accidental seed/file reuse before the blind label file is opened.
            print(f"[WARN] {name}: duplicate seed prediction hashes")
        # Read the blind labels only after every seed prediction file has been
        # written and hashed. The same immutable truth map is then reused.
        truth_path = ROOT / "data" / cfg["dir"] / "test_blind.csv"
        labels = all_labels(truth_path)
        dataset_out = {"protocol": {"dataset": name, "api_calls": 0,
                                    "seed_prediction_sha256": {str(x["seed"]): x["prediction_sha256"] for x in per_seed},
                                    "val_select_sha256": {str(x["seed"]): x["val_select_sha256"] for x in per_seed},
                                    "val_select_files": {str(x["seed"]): x["val_select_path"] for x in per_seed},
                                    "seed_audit": {str(x["seed"]): x["audit"] for x in per_seed}}, "grid": {}}
        for alpha in ALPHAS:
            emp_values = []
            ucb_values = {str(d): [] for d in DELTAS}
            for item in per_seed:
                empirical_tau = select_dual_thresholds(item["val_p"], item["val_y"], alpha, alpha)
                stats = test_risks(item["rows"], labels, *empirical_tau)
                stats.update({"seed": item["seed"], "tau_l": empirical_tau[0], "tau_h": empirical_tau[1],
                              "risk_violation": bool(stats["accept_fpr"] > alpha or stats["reject_fnr"] > alpha)})
                emp_values.append(stats)
                for delta in DELTAS:
                    tau = select_dual_thresholds_ucb(item["val_p"], item["val_y"], alpha, alpha, delta)
                    stats_u = test_risks(item["rows"], labels, *tau)
                    stats_u.update({"seed": item["seed"], "tau_l": tau[0], "tau_h": tau[1], "delta": delta,
                                    "risk_violation": bool(stats_u["accept_fpr"] > alpha or stats_u["reject_fnr"] > alpha)})
                    ucb_values[str(delta)].append(stats_u)
            slot = {"empirical": summarize(emp_values)}
            slot["ucb"] = {delta: summarize(vals) for delta, vals in ucb_values.items()}
            dataset_out["grid"][str(alpha)] = slot
        summary["datasets"][name] = dataset_out
    target = out_dir / "summary.json"
    backup = out_dir / "summary.pre_platt_fix.json"
    if target.exists() and not backup.exists(): backup.write_bytes(target.read_bytes())
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] wrote {target}; 3 datasets x 5 seeds, zero API calls")


if __name__ == "__main__":
    main()
