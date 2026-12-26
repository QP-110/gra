from __future__ import annotations
import math
import re
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
try:
    from sklearn.frozen import FrozenEstimator
except ImportError:
    FrozenEstimator = None
from .calibrator_v2 import CandidateRecord

NUM_TOKEN_RE = re.compile(r"[a-zA-Z]*\d+[a-zA-Z0-9\.-]*")
WORD_RE = re.compile(r"[a-z0-9]+")


def build_pair_features(
    cands: list[CandidateRecord],
    items_a: list[str],
    items_b: list[str],
    modality: str = "text",
    use_calibrated_features: bool = True,
    calibration_active: bool | None = None,
) -> np.ndarray:
    """
    构造模态自适应的候选交互特征：
    - 校准路由使用文本 7 维、图片/视频 5 维特征，其中包含 cal_cos 和 delta_cos。
    - 纯 raw 路由使用文本 5 维、图片/视频 3 维特征，完全不读取 cal_cos。
    """
    if calibration_active is False:
        use_calibrated_features = False
    if use_calibrated_features:
        dim = 7 if modality == "text" else 5
    else:
        dim = 5 if modality == "text" else 3
    if not cands:
        return np.zeros((0, dim), dtype=np.float32)

    feats = np.empty((len(cands), dim), dtype=np.float32)
    for idx, c in enumerate(cands):
        feats[idx, 0] = c.raw_cos
        offset = 1
        if use_calibrated_features:
            feats[idx, 1] = c.cal_cos
            feats[idx, 2] = c.cal_cos - c.raw_cos
            offset = 3
        feats[idx, offset] = c.cal_margin_to_top1
        feats[idx, offset + 1] = 1.0 / (c.rank + 1.0)
        if modality == "text":
            ta = items_a[c.left_idx].lower()
            tb = items_b[c.right_idx].lower()
            nums_a, nums_b = set(NUM_TOKEN_RE.findall(ta)), set(NUM_TOKEN_RE.findall(tb))
            words_a, words_b = set(WORD_RE.findall(ta)), set(WORD_RE.findall(tb))
            feats[idx, offset + 2] = len(nums_a & nums_b) / max(1, len(nums_a | nums_b))
            feats[idx, offset + 3] = len(words_a & words_b) / max(1, len(words_a | words_b))
    return feats


def fit_calibrated_scorer(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    X_cal: np.ndarray,
    y_cal: np.ndarray,
    method: str = "sigmoid",
    seed: int = 42,
):
    base = HistGradientBoostingClassifier(
        max_depth=5,
        learning_rate=0.05,
        max_iter=200,
        l2_regularization=1.0,
        random_state=seed,
    )
    base.fit(X_fit, y_fit)
    if FrozenEstimator is not None:
        calibrator = CalibratedClassifierCV(FrozenEstimator(base), method=method)
    else:
        calibrator = CalibratedClassifierCV(base, method=method, cv="prefit")
    calibrator.fit(X_cal, y_cal)
    return base, calibrator


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    bin_stats = []
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (probs >= lo) & (probs <= hi) if b == n_bins - 1 else (probs >= lo) & (probs < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        avg_conf = float(probs[mask].mean())
        avg_acc = float(y_true[mask].mean())
        ece += (cnt / n) * abs(avg_acc - avg_conf)
        bin_stats.append({
            "bin_lo": round(float(lo), 2),
            "bin_hi": round(float(hi), 2),
            "count": cnt,
            "avg_conf": round(avg_conf, 4),
            "avg_acc": round(avg_acc, 4),
        })
    return round(float(ece), 5), bin_stats


def select_dual_thresholds(
    probs: np.ndarray,
    y_true: np.ndarray,
    max_auto_fp_rate: float = 0.02,
    max_auto_fn_rate: float = 0.02,
    total_positive_count: int | None = None,
    total_negative_count: int | None = None,
) -> tuple[float, float]:
    grid = np.linspace(0.01, 0.99, 99)
    total_pos = max(1, int(y_true.sum()) if total_positive_count is None else int(total_positive_count))
    total_neg = max(1, int(len(y_true)-y_true.sum()) if total_negative_count is None else int(total_negative_count))
    if total_pos < int(y_true.sum()) or total_neg < int(len(y_true)-y_true.sum()):
        raise ValueError("total class counts cannot be smaller than scored candidate class counts")

    tau_l = 0.0
    for t in grid:
        mask = probs <= t
        if mask.any() and (float(y_true[mask].sum()) / total_pos) <= max_auto_fn_rate:
            tau_l = float(t)

    tau_h = 1.0
    for t in grid[::-1]:
        mask = probs >= t
        if mask.any() and (float((1 - y_true[mask]).sum()) / total_neg) <= max_auto_fp_rate:
            tau_h = float(t)

    if tau_l >= tau_h:
        # Re-select a non-overlapping lower threshold from the already
        # risk-feasible grid. A heuristic tau_h-0.05 can add rejected positives
        # and silently break the FNR constraint.
        feasible = []
        for t in grid:
            if t < tau_h:
                mask = probs <= t
                if mask.any() and float(y_true[mask].sum()) / total_pos <= max_auto_fn_rate:
                    feasible.append(float(t))
        if feasible:
            tau_l = feasible[-1]
        else:
            return -1.0, 2.0
    return round(tau_l, 4), round(tau_h, 4)


def clopper_pearson_upper(k: int, n: int, delta: float = 0.05) -> float:
    """One-sided exact Clopper-Pearson upper confidence bound for a binomial rate."""
    if n < 0 or k < 0 or k > n:
        raise ValueError("require 0 <= k <= n")
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    if n == 0 or k == n:
        return 1.0
    try:
        from scipy.stats import beta

        return float(beta.ppf(1.0 - delta, k + 1, n - k))
    except ImportError:
        # For integer beta parameters, the CDF is a finite binomial sum. This
        # bisection computes the same quantile without a scipy dependency.
        target = 1.0 - delta
        total = n + 1

        def cdf(x: float) -> float:
            terms = [
                math.comb(total - 1, j) * x**j * (1.0 - x) ** (total - 1 - j)
                for j in range(k + 1, total)
            ]
            return float(sum(terms))

        lo, hi = 0.0, 1.0
        for _ in range(80):
            mid = (lo + hi) / 2.0
            if cdf(mid) < target:
                lo = mid
            else:
                hi = mid
        return hi


def select_dual_thresholds_ucb(
    probs: np.ndarray,
    y_true: np.ndarray,
    max_auto_fp_rate: float = 0.02,
    max_auto_fn_rate: float = 0.02,
    delta: float = 0.05,
    total_positive_count: int | None = None,
    total_negative_count: int | None = None,
) -> tuple[float, float]:
    """Select dual thresholds with simultaneous one-sided binomial risk bounds.

    Both sides use the same population-risk definitions as the empirical router:
    FNR = rejected positives / all positives, and FPR = accepted negatives / all
    negatives. For k errors among n relevant class members, the one-sided exact
    Clopper-Pearson upper bound is Beta^{-1}(1-delta_adj; k+1, n-k), with bound
    1 when n=0 or k=n. Bonferroni uses delta_adj=delta/(2*|G|), covering both
    threshold families over the entire searched grid. If the selected bands
    overlap, the safe fallback is (-1, 2), which routes every valid probability
    to Review and therefore cannot violate either automatic-action risk bound.
    """
    if len(probs) != len(y_true):
        raise ValueError("probs and y_true must have equal length")
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    if np.any(~np.isfinite(probs)) or np.any((probs < 0) | (probs > 1)):
        raise ValueError("probs must be finite calibrated probabilities in [0, 1]")
    grid = np.unique(np.r_[np.linspace(0.0, 1.0, 1001), np.asarray(probs, dtype=float)])
    delta_adjusted = delta / (2.0 * max(1, len(grid)))
    total_pos = int(y_true.sum()) if total_positive_count is None else int(total_positive_count)
    total_neg = int(len(y_true) - int(y_true.sum())) if total_negative_count is None else int(total_negative_count)
    if total_pos < int(y_true.sum()) or total_neg < int(len(y_true)-int(y_true.sum())):
        raise ValueError("total class counts cannot be smaller than scored candidate class counts")
    tau_l = 0.0
    for threshold in grid:
        mask = probs <= threshold
        # FNR trials are all positives, not only records selected for rejection.
        if mask.any() and total_pos and clopper_pearson_upper(
            int(y_true[mask].sum()), total_pos, delta_adjusted
        ) <= max_auto_fn_rate:
            tau_l = float(threshold)
    tau_h = 1.0
    for threshold in grid[::-1]:
        mask = probs >= threshold
        errors = int((1 - y_true[mask]).sum()) if mask.any() else 0
        # FPR trials are all negatives, not only records selected for acceptance.
        if mask.any() and total_neg and clopper_pearson_upper(
            errors, total_neg, delta_adjusted
        ) <= max_auto_fp_rate:
            tau_h = float(threshold)
    if tau_l >= tau_h:
        return -1.0, 2.0
    # Keep the exact grid/candidate score. Rounding could move a probability
    # across a <=/>= boundary and invalidate the selected empirical mask.
    return float(tau_l), float(tau_h)


def route_candidates(probs: np.ndarray, tau_l: float, tau_h: float) -> np.ndarray:
    decisions = np.full(len(probs), "review", dtype=object)
    decisions[probs <= tau_l] = "reject"
    decisions[probs >= tau_h] = "accept"
    return decisions
