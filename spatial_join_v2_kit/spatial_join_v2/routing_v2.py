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
) -> np.ndarray:
    """
    构造模态自适应的候选交互特征：
    - 校准路由使用文本 7 维、图片/视频 5 维特征，其中包含 cal_cos 和 delta_cos。
    - 纯 raw 路由使用文本 5 维、图片/视频 3 维特征，完全不读取 cal_cos。
    """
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
) -> tuple[float, float]:
    grid = np.linspace(0.01, 0.99, 99)
    total_pos = max(1, int(y_true.sum()))

    tau_l = 0.0
    for t in grid:
        mask = probs <= t
        if mask.any() and (float(y_true[mask].sum()) / total_pos) <= max_auto_fn_rate:
            tau_l = float(t)

    tau_h = 1.0
    for t in grid[::-1]:
        mask = probs >= t
        if mask.any() and (float((1 - y_true[mask]).sum()) / float(mask.sum())) <= max_auto_fp_rate:
            tau_h = float(t)

    if tau_l >= tau_h:
        tau_l = max(0.0, round(tau_h - 0.05, 4))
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
) -> tuple[float, float]:
    """Select thresholds whose empirical error-rate upper bounds meet the risks."""
    if len(probs) != len(y_true):
        raise ValueError("probs and y_true must have equal length")
    if not 0 < delta < 1:
        raise ValueError("delta must be in (0, 1)")
    grid = np.unique(np.r_[np.linspace(0.0, 1.0, 1001), np.asarray(probs, dtype=float)])
    tau_l = 0.0
    for threshold in grid:
        mask = probs <= threshold
        if mask.any() and clopper_pearson_upper(int(y_true[mask].sum()), int(mask.sum()), delta) <= max_auto_fn_rate:
            tau_l = float(threshold)
    tau_h = 1.0
    for threshold in grid[::-1]:
        mask = probs >= threshold
        errors = int((1 - y_true[mask]).sum()) if mask.any() else 0
        if mask.any() and clopper_pearson_upper(errors, int(mask.sum()), delta) <= max_auto_fp_rate:
            tau_h = float(threshold)
    if tau_l >= tau_h:
        tau_l = max(0.0, round(tau_h - 0.05, 4))
    return round(tau_l, 4), round(tau_h, 4)


def route_candidates(probs: np.ndarray, tau_l: float, tau_h: float) -> np.ndarray:
    decisions = np.full(len(probs), "review", dtype=object)
    decisions[probs <= tau_l] = "reject"
    decisions[probs >= tau_h] = "accept"
    return decisions
