"""Build a concise machine-readable index of all completed results_v3 JSON."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_v3"


def main():
    files = []
    for path in sorted(OUT.rglob("*.json")):
        rel = path.relative_to(OUT).as_posix()
        if rel == "stage1_index.json":
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            files.append({"path": rel, "parse_error": str(exc)})
            continue
        record = {"path": rel, "bytes": path.stat().st_size}
        if isinstance(data, dict):
            record["keys"] = list(data.keys())
            if "dataset" in data:
                record["dataset"] = data["dataset"]
            if "per_seed" in data:
                record["per_seed_count"] = len(data["per_seed"])
            if "protocol" in data:
                record["remote_api_calls"] = data["protocol"].get("remote_api_calls",
                                                     data["protocol"].get("api_calls", 0))
        files.append(record)
    root = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    concise = {}
    for name, ds in root.get("datasets", {}).items():
        concise[name] = {
            "calibration_active_seeds": sum(x["calibrator_audit"]["calibration_active"] for x in ds["per_seed"]),
            "train_cal_recall_best_mean": sum(x["calibrator_audit"]["train_cal_recall_best"] for x in ds["per_seed"]) / len(ds["per_seed"]),
            "fixed_ucb_alpha_0.05": ds["mean_sample_std"].get("fixed_grid_ltt_ucb_alpha_0.05"),
            "fixed_ucb_alpha_0.05_thresholds_and_violations": ds["threshold_mean_sample_std_and_violations"].get("fixed_grid_ltt_ucb_alpha_0.05"),
            "entity_disjoint": ds["protocol"]["entity_disjoint"],
        }
    index = {
        "title": "Stage 1 experiment artifact index",
        "protocol": {"seeds": [11, 29, 47, 83, 101], "top_k": 20,
                     "all_results_zero_api": True, "test_predictions_locked_before_scoring": True},
        "risk_matrix_key_metrics": concise,
        "json_files": files,
        "uncompleted_or_not_claimed": [
            "Full-set fine-tuning Cross-Encoder: code has been upgraded to all train_fit rows, max 3 epochs, val_select early stopping, and 2e-5 learning rate. The CPU run was interrupted after two DBLP-ACM seeds because the full run exceeded the available execution window. Existing cross_encoder/*.json summaries remain legacy 1-epoch/320-row artifacts and must not be used as the upgraded result.",
            "Separate BARGAIN/LOTUS implementation: not run. The risk experiment is a local single-agent cascade with a mock review oracle.",
            "Real-data HNSW candidate recall and closed-world mock-oracle F1 are measured in faiss_real/summary.json for the three full-table ER datasets. PAWS and Pet remain pair-labelled modalities, so their FAISS end-to-end closed-world metrics remain null.",
            "Legacy hard-coded fn_debiased comparison: included as a strict-inductive train_fit-only negative-pool ablation in calibrator_ablation/*/summary.json.",
            "Transductive pool ablation: excluded from v3 experiments because it violates the required strict-inductive main protocol.",
        ],
    }
    (OUT / "stage1_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    print(f"indexed {len(files)} JSON files at {OUT / 'stage1_index.json'}")


if __name__ == "__main__":
    main()

