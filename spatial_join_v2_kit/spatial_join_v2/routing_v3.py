"""Cross-fitted probability calibration and fixed-grid finite-family risk routing."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .routing_v2 import clopper_pearson_upper


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-8, 1 - 1e-8)
    return np.log(p / (1 - p))


@dataclass
class OOFProbabilityCalibrator:
    base_estimator: object
    method: str
    calibrator: object
    temperature: float | None = None

    def predict_proba(self, X):
        raw = np.asarray(self.base_estimator.predict_proba(X))[:, 1]
        if self.method == "platt":
            p = self.calibrator.predict_proba(_logit(raw).reshape(-1, 1))[:, 1]
        elif self.method == "isotonic":
            p = self.calibrator.predict(raw)
        elif self.method == "temperature":
            z = _logit(raw) / float(self.temperature)
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))
        else:
            raise ValueError(f"unsupported calibration method {self.method}")
        return np.column_stack([1.0 - p, p])


def fit_oof_probability_calibrator(X, y, estimator, method="platt", n_splits=5, seed=11):
    """Fit base models on train_fit folds and calibrate their OOF probabilities."""
    X, y = np.asarray(X), np.asarray(y, dtype=int)
    if method not in {"platt", "isotonic", "temperature"}:
        raise ValueError("method must be platt, isotonic, or temperature")
    if len(np.unique(y)) != 2:
        raise ValueError("OOF calibration requires both classes")
    counts = np.bincount(y, minlength=2)
    folds = min(int(n_splits), int(counts.min()))
    if folds < 2:
        raise ValueError("not enough examples per class for stratified OOF calibration")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = np.full(len(y), np.nan, dtype=float)
    for tr, va in cv.split(X, y):
        fitted = clone(estimator).fit(X[tr], y[tr])
        oof[va] = fitted.predict_proba(X[va])[:, 1]
    final_base = clone(estimator).fit(X, y)
    if not np.all(np.isfinite(oof)):
        raise RuntimeError("OOF predictions are incomplete")
    if method == "platt":
        calibrator = LogisticRegression(solver="lbfgs", random_state=seed)
        calibrator.fit(_logit(oof).reshape(-1, 1), y)
        return OOFProbabilityCalibrator(final_base, method, calibrator), {
            "method": method, "n_splits": folds, "calibration_rows": int(len(y)),
            "calibration_source": "train_fit_out_of_fold", "seed": int(seed),
        }
    if method == "isotonic":
        calibrator = IsotonicRegression(out_of_bounds="clip").fit(oof, y)
        return OOFProbabilityCalibrator(final_base, method, calibrator), {
            "method": method, "n_splits": folds, "calibration_rows": int(len(y)),
            "calibration_source": "train_fit_out_of_fold", "seed": int(seed),
        }
    # Temperature is selected only from OOF logits, never val_select/test labels.
    grid = np.geomspace(0.05, 20.0, 401)
    z = _logit(oof)
    losses = [np.mean(np.logaddexp(0.0, z / t) - y * z / t) for t in grid]
    temp = float(grid[int(np.argmin(losses))])
    return OOFProbabilityCalibrator(final_base, method, None, temp), {
        "method": method, "n_splits": folds, "calibration_rows": int(len(y)),
        "calibration_source": "train_fit_out_of_fold", "temperature": temp, "seed": int(seed),
    }


def fixed_grid_ltt_ucb(
    probs,
    y_true,
    alpha=0.05,
    delta=0.05,
    grid_size=99,
    total_positive_count=None,
    total_negative_count=None,
):
    """Bonferroni CP bounds on a fixed, data-independent, finite threshold grid."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(y_true, dtype=int)
    if p.shape != y.shape or p.ndim != 1:
        raise ValueError("probs and y_true must be same-length vectors")
    if np.any(~np.isfinite(p)) or np.any((p < 0) | (p > 1)) or np.any((y != 0) & (y != 1)):
        raise ValueError("probabilities must be in [0,1] and labels binary")
    if not 0 < alpha < 1 or not 0 < delta < 1 or grid_size not in (99, 199):
        raise ValueError("invalid alpha/delta or grid_size (must be 99 or 199)")
    grid = np.linspace(0.01, 0.99, grid_size)
    n_pos = int(y.sum()) if total_positive_count is None else int(total_positive_count)
    n_neg = int(len(y) - y.sum()) if total_negative_count is None else int(total_negative_count)
    if n_pos < int(y.sum()) or n_neg < int((1 - y).sum()):
        raise ValueError("population class counts cannot be smaller than observed counts")
    delta_each = delta / (2 * len(grid))
    tau_l, tau_h = -1.0, 2.0
    for t in grid:
        mask = p <= t
        if n_pos > 0 and mask.any():
            k = int(y[mask].sum())
            if clopper_pearson_upper(k, n_pos, delta_each) <= alpha:
                tau_l = float(t)
    for t in grid[::-1]:
        mask = p >= t
        if n_neg > 0 and mask.any():
            k = int((1 - y[mask]).sum())
            if clopper_pearson_upper(k, n_neg, delta_each) <= alpha:
                tau_h = float(t)
    if tau_l >= tau_h:
        return -1.0, 2.0
    return tau_l, tau_h


def shift_distance(reference_probs, target_probs, method="wasserstein"):
    """Unlabelled probability-distribution shift, measured before target scoring."""
    a, b = np.asarray(reference_probs, dtype=float), np.asarray(target_probs, dtype=float)
    if a.size == 0 or b.size == 0 or np.any(~np.isfinite(a)) or np.any(~np.isfinite(b)):
        raise ValueError("both shift samples must be non-empty and finite")
    if np.any((a < 0) | (a > 1)) or np.any((b < 0) | (b > 1)):
        raise ValueError("probabilities must be in [0,1]")
    if method == "wasserstein":
        grid = np.linspace(0.0, 1.0, 1001)
        qa, qb = np.quantile(a, grid), np.quantile(b, grid)
        return float(np.mean(np.abs(qa - qb)))
    if method == "ks":
        from scipy.stats import ks_2samp
        return float(ks_2samp(a, b, alternative="two-sided", method="auto").statistic)
    raise ValueError("method must be wasserstein or ks")


def shift_aware_ltt_ucb(
    val_probs,
    val_y,
    target_unlabelled_probs,
    alpha=0.05,
    delta=0.05,
    eta=1.0,
    distance="wasserstein",
    grid_size=99,
    total_positive_count=None,
    total_negative_count=None,
):
    """Conservatively shrink the val-side risk budget using unlabelled shift."""
    d = shift_distance(val_probs, target_unlabelled_probs, distance)
    alpha_eff = max(float(alpha) - float(eta) * d, float(alpha) / 4.0)
    lo, hi = fixed_grid_ltt_ucb(
        val_probs, val_y, alpha_eff, delta, grid_size,
        total_positive_count, total_negative_count,
    )
    return (lo, hi), {
        "alpha_requested": float(alpha), "alpha_effective": alpha_eff,
        "shift_distance": d, "shift_metric": distance, "eta": float(eta),
        "grid_size": int(grid_size),
    }

