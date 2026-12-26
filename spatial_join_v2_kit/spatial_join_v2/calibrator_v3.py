"""Strict-inductive residual calibration with adaptive per-negative debiasing.

This module is deliberately separate from v2 so frozen v2 experiments remain
reproducible. Every negative is drawn from the explicitly supplied train_fit
pool. False-negative suspicion is estimated only from train_fit positive pairs.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .calibrator_v2 import ResidualCalibratorV2, apply_calibrator


def adaptive_false_negative_parameters(
    raw_left: np.ndarray,
    raw_right: np.ndarray,
    positive_pairs: set[tuple[int, int]],
    gamma: float = 0.5,
) -> dict[str, float]:
    """Estimate the suspicion boundary from train_fit positive similarities."""
    if not positive_pairs:
        raise ValueError("positive_pairs must contain train_fit positives")
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    pairs = np.asarray(sorted(positive_pairs), dtype=np.int64)
    if pairs[:, 0].max() >= len(raw_left) or pairs[:, 1].max() >= len(raw_right):
        raise ValueError("positive pair index outside train_fit vectors")
    similarities = np.einsum("ij,ij->i", raw_left[pairs[:, 0]], raw_right[pairs[:, 1]])
    mu = float(np.mean(similarities))
    sigma = float(np.std(similarities, ddof=0))
    return {
        "positive_similarity_mean": mu,
        "positive_similarity_std": sigma,
        "gamma": float(gamma),
        "theta_fn": mu - gamma * sigma,
        "tau_fn": max(sigma / 2.0, 0.02),
    }


def adaptive_per_negative_infonce(
    positive_logits: torch.Tensor,
    negative_logits: torch.Tensor,
    raw_negative_similarities: torch.Tensor,
    theta_fn: float,
    tau_fn: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """InfoNCE with each suspected false negative downweighted in its denominator."""
    if negative_logits.ndim != 2 or raw_negative_similarities.shape != negative_logits.shape:
        raise ValueError("negative logits and raw similarities must be equal [batch, M] arrays")
    if positive_logits.ndim == 2 and positive_logits.shape[1] == 1:
        positive_logits = positive_logits[:, 0]
    if positive_logits.ndim != 1 or len(positive_logits) != len(negative_logits):
        raise ValueError("positive_logits must have shape [batch]")
    if tau_fn <= 0:
        raise ValueError("tau_fn must be positive")
    weights = torch.sigmoid((theta_fn - raw_negative_similarities) / tau_fn)
    # Clamp protects logsumexp from exact underflow while preserving zero-weight behavior.
    neg_terms = negative_logits + torch.log(weights.clamp_min(torch.finfo(weights.dtype).tiny))
    all_terms = torch.cat([positive_logits[:, None], neg_terms], dim=1)
    losses = torch.logsumexp(all_terms, dim=1) - positive_logits
    return losses.mean(), weights


def saturation_gate(
    raw_recall: float,
    calibrated_recall: float,
    best_epoch: int | None,
    epsilon: float = 0.002,
) -> dict[str, float | int | bool]:
    """Disable calibrated downstream features when validation gain saturates."""
    if epsilon < 0:
        raise ValueError("epsilon must be non-negative")
    delta = float(calibrated_recall - raw_recall)
    active = bool(best_epoch not in (None, 0) and delta >= epsilon)
    return {
        "calibration_active": active,
        "raw_recall": float(raw_recall),
        "calibrated_recall": float(calibrated_recall),
        "recall_delta": delta,
        "best_epoch": best_epoch,
        "epsilon": float(epsilon),
    }


def apply_saturation_gate(raw_vectors: np.ndarray, calibrated_vectors: np.ndarray, calibration_active: bool) -> np.ndarray:
    """Return raw vectors when the validation gate is inactive."""
    if raw_vectors.shape != calibrated_vectors.shape:
        raise ValueError("raw and calibrated vector shapes must match")
    return calibrated_vectors if calibration_active else raw_vectors


def train_calibrator_v3(
    raw_left: np.ndarray,
    raw_right: np.ndarray,
    fit_positive_pairs: set[tuple[int, int]],
    monitor_left: np.ndarray,
    monitor_right: np.ndarray,
    monitor_positive_pairs: set[tuple[int, int]],
    *,
    hidden_dim: int = 64,
    top_m_neg: int = 24,
    epochs: int = 30,
    batch_size: int = 128,
    patience: int = 5,
    temperature: float = 0.12,
    lambda_reg: float = 0.5,
    dropout: float = 0.3,
    dynamic_negatives: bool = True,
    use_residual: bool = True,
    use_anchor: bool = True,
    gamma: float = 0.5,
    adaptive_debias: bool = True,
    fn_filter_quantile: float | None = None,
    early_stopping: bool = True,
    monitor_top_k: int = 10,
    gate_epsilon: float = 0.002,
    seed: int = 11,
    device: str = "cpu",
) -> tuple[ResidualCalibratorV2, dict]:
    """Fit only on strict train_fit vectors and emit a validated saturation gate."""
    if epochs <= 0 or patience <= 0 or top_m_neg <= 0 or batch_size <= 0:
        raise ValueError("epochs, patience, top_m_neg and batch_size must be positive")
    if not fit_positive_pairs:
        raise ValueError("fit_positive_pairs must be non-empty")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    L0 = np.asarray(raw_left, dtype=np.float32)
    R0 = np.asarray(raw_right, dtype=np.float32)
    params = adaptive_false_negative_parameters(L0, R0, fit_positive_pairs, gamma)
    samples_pos = sorted(fit_positive_pairs)
    by_left: dict[int, set[int]] = {}
    for i, j in samples_pos:
        if i < 0 or i >= len(L0) or j < 0 or j >= len(R0):
            raise ValueError("fit pair index outside supplied train_fit vectors")
        by_left.setdefault(i, set()).add(j)
    model = ResidualCalibratorV2(L0.shape[1], hidden_dim, dropout, use_residual).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=5e-2)
    L = torch.as_tensor(L0, dtype=torch.float32, device=device)
    R = torch.as_tensor(R0, dtype=torch.float32, device=device)
    epoch0 = _recall_at_k(monitor_left, monitor_right, monitor_positive_pairs, monitor_top_k)
    best_recall, best_epoch = epoch0, 0
    best_state = deepcopy(model.state_dict())
    stale, epochs_run = 0, 0
    losses: list[float] = []
    recall_history = [epoch0]
    fixed_samples = _mine(L0, R0, by_left, samples_pos, top_m_neg, fn_filter_quantile)
    for epoch in range(1, epochs + 1):
        if dynamic_negatives:
            model.eval()
            with torch.no_grad():
                a = model(L).cpu().numpy()
                b = model(R).cpu().numpy()
            samples = _mine(a, b, by_left, samples_pos, top_m_neg, fn_filter_quantile)
        else:
            samples = fixed_samples
        if not samples:
            raise ValueError("no train_fit rows have enough eligible negatives")
        model.train()
        order = rng.permutation(len(samples))
        epoch_loss: list[float] = []
        for start in range(0, len(order), batch_size):
            batch = [samples[int(k)] for k in order[start : start + batch_size]]
            ai = torch.tensor([x[0] for x in batch], dtype=torch.long, device=device)
            pj = torch.tensor([x[1] for x in batch], dtype=torch.long, device=device)
            nj = torch.as_tensor(np.stack([x[2] for x in batch]), dtype=torch.long, device=device)
            q, p = model(L[ai]), model(R[pj])
            n = model(R[nj.reshape(-1)]).view(len(batch), top_m_neg, -1)
            pos_logits = (q * p).sum(-1) / temperature
            neg_logits = torch.einsum("bd,bmd->bm", q, n) / temperature
            if adaptive_debias:
                raw_sim = torch.as_tensor(
                    np.asarray([L0[i] @ R0[negs].T for i, _, negs in batch], dtype=np.float32),
                    dtype=torch.float32,
                    device=device,
                )
                contrastive, _ = adaptive_per_negative_infonce(
                    pos_logits, neg_logits, raw_sim, params["theta_fn"], params["tau_fn"]
                )
            else:
                contrastive = (torch.logsumexp(torch.cat([pos_logits[:, None], neg_logits], dim=1), dim=1) - pos_logits).mean()
            if use_anchor:
                reg = torch.cat([
                    (q - L[ai]).reshape(-1),
                    (p - R[pj]).reshape(-1),
                    (n - R[nj.reshape(-1)].view_as(n)).reshape(-1),
                ]).pow(2).mean()
            else:
                reg = contrastive.new_zeros(())
            loss = contrastive + lambda_reg * reg
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            epoch_loss.append(float(loss.detach().cpu()))
        epochs_run = epoch
        losses.append(float(np.mean(epoch_loss)))
        ml = apply_calibrator(model, monitor_left, device)
        mr = apply_calibrator(model, monitor_right, device)
        score = _recall_at_k(ml, mr, monitor_positive_pairs, monitor_top_k)
        recall_history.append(score)
        if score > best_recall + 1e-12:
            best_recall, best_epoch, best_state, stale = score, epoch, deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if early_stopping and stale >= patience:
                break
    if early_stopping:
        model.load_state_dict(best_state)
    calibrated_left = apply_calibrator(model, monitor_left, device)
    calibrated_right = apply_calibrator(model, monitor_right, device)
    calibrated_recall = _recall_at_k(calibrated_left, calibrated_right, monitor_positive_pairs, monitor_top_k)
    gate = saturation_gate(epoch0, calibrated_recall, best_epoch, gate_epsilon)
    model.eval()
    audit = {
        "negative_pool_mode": "inductive_strict",
        "negative_pool_left_size": int(len(L0)),
        "negative_pool_right_size": int(len(R0)),
        "hard_negatives_per_positive": int(top_m_neg),
        "dynamic_negatives": bool(dynamic_negatives),
        "adaptive_debias": bool(adaptive_debias),
        "fn_filter_quantile": fn_filter_quantile,
        "fn_filter_quantile_applied_in_dynamic_and_fixed": fn_filter_quantile is not None,
        **params,
        "epochs_requested": int(epochs),
        "epochs_run": int(epochs_run),
        "early_stopping": bool(early_stopping),
        "early_stopping_patience": int(patience),
        "hidden_dim": int(hidden_dim),
        "batch_size": int(batch_size),
        "learning_rate": 3e-4,
        "weight_decay": 5e-2,
        "temperature": float(temperature),
        "lambda_reg": float(lambda_reg),
        "dropout": float(dropout),
        "use_residual": bool(use_residual),
        "use_anchor": bool(use_anchor),
        "gate_epsilon": float(gate_epsilon),
        "best_epoch": int(best_epoch),
        "monitor_top_k": int(monitor_top_k),
        "train_cal_recall_epoch0": float(epoch0),
        "train_cal_recall_best": float(best_recall),
        "loss_history": losses,
        **gate,
        "seed": int(seed),
    }
    return model, audit


def _mine(left, right, by_left, positives, top_m, fn_filter_quantile):
    sim = left @ right.T
    result = []
    for i, j in positives:
        order = np.argsort(-sim[i], kind="mergesort")
        candidates = [int(x) for x in order if int(x) not in by_left[i]]
        if fn_filter_quantile is not None and candidates:
            if not 0.0 <= fn_filter_quantile <= 1.0:
                raise ValueError("fn_filter_quantile must be in [0, 1]")
            threshold = float(np.quantile(sim[i, candidates], fn_filter_quantile))
            candidates = [j for j in candidates if float(sim[i, j]) < threshold]
        negs = candidates[:top_m]
        if len(negs) == top_m:
            result.append((i, j, np.asarray(negs, dtype=np.int64)))
    return result


def _recall_at_k(left, right, positives, k):
    if not positives:
        return 0.0
    sim = left @ right.T
    hits = 0
    for i, j in positives:
        top = np.argsort(-sim[i], kind="mergesort")[: min(k, sim.shape[1])]
        hits += int(j in top)
    return float(hits / len(positives))

