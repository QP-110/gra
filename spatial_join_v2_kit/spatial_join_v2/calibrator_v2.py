from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class CandidateRecord:
    left_idx: int
    right_idx: int
    rank: int
    raw_cos: float
    cal_cos: float
    cal_margin_to_top1: float


class ResidualCalibratorV2(nn.Module):
    """
    轻量残差空间校准器: q = normalize(x + W2 * GELU(LN(W1 * x + b1)) + b2)
    第二层零初始化，保证初始状态严格等价于冻结原始向量空间。
    """

    def __init__(
        self, dim: int, hidden_dim: int = 64, dropout: float = 0.3, use_residual: bool = True
    ):
        super().__init__()
        self.use_residual = use_residual
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, dim)
        if use_residual:
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.drop(F.gelu(self.norm(self.fc1(x))))
        output = x + self.fc2(h) if self.use_residual else self.fc2(h)
        return F.normalize(output, p=2, dim=-1)


def mine_hard_negatives(
    emb_left: np.ndarray,
    emb_right: np.ndarray,
    pos_pairs: set[tuple[int, int]],
    top_m: int = 24,
    fn_filter_quantile: float | None = None,
) -> list[tuple[int, int, list[int]]]:
    """在冻结向量空间中，为每个正例左对象挖掘 top_m 个最难区分的异实体右对象。"""
    sim = emb_left @ emb_right.T
    pos_by_left: dict[int, set[int]] = {}
    for i, j in pos_pairs:
        pos_by_left.setdefault(i, set()).add(j)

    samples: list[tuple[int, int, list[int]]] = []
    for i, pos_js in sorted(pos_by_left.items()):
        # 稳定排序以保证可复现性
        order = np.argsort(-sim[i], kind="mergesort")
        candidates = [int(j) for j in order if int(j) not in pos_js]
        if fn_filter_quantile is not None and candidates:
            threshold = float(np.quantile(sim[i, candidates], fn_filter_quantile))
            candidates = [j for j in candidates if float(sim[i, j]) < threshold]
        hard_negs = candidates[:top_m]
        if len(hard_negs) < top_m:
            continue
        for j in sorted(pos_js):
            samples.append((i, j, hard_negs))
    return samples


def train_calibrator(
    emb_left: np.ndarray,
    emb_right: np.ndarray,
    pos_pairs: set[tuple[int, int]],
    hidden_dim: int = 64,
    top_m_neg: int = 24,
    epochs: int = 30,
    batch_size: int = 128,
    lr: float = 3e-4,
    weight_decay: float = 5e-2,
    temperature: float = 0.12,
    lambda_reg: float = 0.5,
    dropout: float = 0.3,
    monitor_emb_left: np.ndarray | None = None,
    monitor_emb_right: np.ndarray | None = None,
    monitor_pos_pairs: set[tuple[int, int]] | None = None,
    monitor_top_k: int = 10,
    early_stopping_patience: int = 5,
    dynamic_negatives: bool = True,
    early_stopping: bool = True,
    use_residual: bool = True,
    negative_pool_left: np.ndarray | None = None,
    negative_pool_right: np.ndarray | None = None,
    negative_pool_pos_pairs: set[tuple[int, int]] | None = None,
    inductive_negative_pool: bool = True,
    fn_filter_quantile: float | None = None,
    fn_debiased: bool = False,
    seed: int = 42,
    device: str = "cpu",
) -> tuple[ResidualCalibratorV2, dict]:
    """训练校准器。

    When ``negative_pool_left/right`` are supplied, hard negatives and all
    contrastive batches are mined exclusively from that pool.  The Phase 2
    inductive protocol passes train_fit vectors here, while callers can leave
    the pool unset for the historical transductive behavior.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    if (negative_pool_left is None) != (negative_pool_right is None):
        raise ValueError("negative_pool_left and negative_pool_right must be provided together")
    if negative_pool_left is None:
        pool_left, pool_right = emb_left, emb_right
        pool_pos_pairs = pos_pairs
        pool_mode = "transductive_legacy"
    else:
        pool_left, pool_right = negative_pool_left, negative_pool_right
        pool_pos_pairs = negative_pool_pos_pairs if negative_pool_pos_pairs is not None else pos_pairs
        pool_mode = "inductive_strict" if inductive_negative_pool else "transductive_legacy"
    positive_samples = sorted(pool_pos_pairs)
    if not positive_samples:
        raise ValueError("No valid hard-negative training samples constructed.")
    if max(i for i, _ in positive_samples) >= len(pool_left) or max(j for _, j in positive_samples) >= len(pool_right):
        raise ValueError("negative_pool_pos_pairs index exceeds negative pool bounds")

    if (monitor_emb_left is None) != (monitor_emb_right is None):
        raise ValueError("Both monitor embeddings must be provided together.")
    if monitor_emb_left is not None and not monitor_pos_pairs:
        raise ValueError("monitor_pos_pairs must be non-empty when monitor embeddings are provided.")

    model = ResidualCalibratorV2(
        dim=pool_left.shape[1], hidden_dim=hidden_dim, dropout=dropout, use_residual=use_residual
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    L = torch.tensor(pool_left, dtype=torch.float32, device=device)
    R = torch.tensor(pool_right, dtype=torch.float32, device=device)

    def recall_at_k(left_vectors, right_vectors, positive_pairs, k):
        if not positive_pairs:
            return 0.0
        similarity = left_vectors @ right_vectors.T
        top_k = min(k, similarity.shape[1])
        retrieved = set()
        for left_idx in range(similarity.shape[0]):
            order = np.argsort(-similarity[left_idx], kind="mergesort")[:top_k]
            retrieved.update((left_idx, int(right_idx)) for right_idx in order)
        return len(retrieved & set(positive_pairs)) / max(1, len(positive_pairs))

    if monitor_emb_left is not None:
        epoch0_recall = recall_at_k(monitor_emb_left, monitor_emb_right, monitor_pos_pairs, monitor_top_k)
    else:
        epoch0_recall = None

    best_state = deepcopy(model.state_dict())
    best_epoch = 0
    best_recall = epoch0_recall
    stale_epochs = 0
    loss_history: list[float] = []
    recall_history: list[float] = []
    epochs_run = 0
    skipped_insufficient_neg_groups = 0
    fixed_samples = mine_hard_negatives(
        pool_left, pool_right, pool_pos_pairs, top_m=top_m_neg, fn_filter_quantile=fn_filter_quantile
    )
    if not dynamic_negatives and not fixed_samples:
        raise ValueError("No valid fixed hard-negative training samples constructed.")
    for epoch in range(1, epochs + 1):
        if dynamic_negatives:
            model.eval()
            with torch.no_grad():
                train_left = model(L).cpu().numpy()
                train_right = model(R).cpu().numpy()
            dynamic_sim = train_left @ train_right.T
            samples: list[tuple[int, int, list[int]]] = []
            pos_by_left: dict[int, set[int]] = {}
            for left_idx, right_idx in positive_samples:
                pos_by_left.setdefault(left_idx, set()).add(right_idx)
            skipped_left_idxs: set[int] = set()
            for left_idx, right_idx in positive_samples:
                order = np.argsort(-dynamic_sim[left_idx], kind="mergesort")
                candidates = [int(candidate) for candidate in order if int(candidate) not in pos_by_left[left_idx]]
                if fn_filter_quantile is not None and candidates:
                    if not 0.0 <= fn_filter_quantile <= 1.0:
                        raise ValueError("fn_filter_quantile must be in [0, 1]")
                    # Match fixed mode: remove candidates at/above each anchor's
                    # quantile boundary, then take the first top_m_neg survivors.
                    threshold = float(np.quantile(dynamic_sim[left_idx, candidates], fn_filter_quantile))
                    candidates = [j for j in candidates if float(dynamic_sim[left_idx, j]) < threshold]
                hard_negs = candidates[:top_m_neg]
                if len(hard_negs) == top_m_neg:
                    samples.append((left_idx, right_idx, hard_negs))
                elif left_idx not in skipped_left_idxs:
                    skipped_left_idxs.add(left_idx)
                    skipped_insufficient_neg_groups += 1
        else:
            samples = fixed_samples
        if not samples:
            if dynamic_negatives:
                break
            raise ValueError("No valid dynamic hard-negative training samples constructed.")

        model.train()
        perm = rng.permutation(len(samples))
        epoch_losses = []
        for start in range(0, len(samples), batch_size):
            idxs = perm[start : start + batch_size]
            batch = [samples[k] for k in idxs]
            anc_idx = torch.tensor([b[0] for b in batch], dtype=torch.long, device=device)
            pos_idx = torch.tensor([b[1] for b in batch], dtype=torch.long, device=device)
            neg_idx = torch.tensor([b[2] for b in batch], dtype=torch.long, device=device)

            q = model(L[anc_idx])
            p = model(R[pos_idx])
            n = model(R[neg_idx.reshape(-1)]).view(len(batch), top_m_neg, q.size(-1))

            pos_logit = (q * p).sum(dim=-1, keepdim=True) / temperature
            neg_logits = torch.bmm(n, q.unsqueeze(-1)).squeeze(-1) / temperature
            logits = torch.cat([pos_logit, neg_logits], dim=1)
            labels = torch.zeros(len(batch), dtype=torch.long, device=device)

            anchor_reg = torch.cat([
                (q - L[anc_idx]).pow(2),
                (p - R[pos_idx]).pow(2),
                (n - R[neg_idx.reshape(-1)].view(len(batch), top_m_neg, q.size(-1))).pow(2).reshape(-1, q.size(-1)),
            ], dim=0).mean()
            sample_weights = torch.ones(len(batch), dtype=torch.float32, device=device)
            if fn_filter_quantile is not None or fn_debiased:
                batch_anchors = [b[0] for b in batch]
                batch_negs = np.asarray([b[2] for b in batch], dtype=np.int64)
                raw_neg_sim = np.asarray(
                    [pool_left[a] @ pool_right[negs].T for a, negs in zip(batch_anchors, batch_negs)],
                    dtype=np.float32,
                )
                if fn_filter_quantile is not None:
                    threshold = float(np.quantile(raw_neg_sim, fn_filter_quantile))
                    sample_weights *= torch.tensor(
                        np.where(raw_neg_sim.max(axis=1) >= threshold, 0.25, 1.0),
                        dtype=torch.float32,
                        device=device,
                    )
                if fn_debiased:
                    debias = 1.0 / (1.0 + np.exp(np.clip((raw_neg_sim.mean(axis=1) - 0.8) / 0.03, -20, 20)))
                    sample_weights *= torch.tensor(debias, dtype=torch.float32, device=device)
            per_sample = F.cross_entropy(logits, labels, reduction="none")
            loss = (per_sample * sample_weights).mean() + lambda_reg * anchor_reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_losses.append(float(loss.item()))
        loss_history.append(float(np.mean(epoch_losses)))
        epochs_run = epoch

        if monitor_emb_left is not None:
            monitor_left_cal = apply_calibrator(model, monitor_emb_left, device=device)
            monitor_right_cal = apply_calibrator(model, monitor_emb_right, device=device)
            monitor_recall = recall_at_k(
                monitor_left_cal,
                monitor_right_cal,
                monitor_pos_pairs,
                monitor_top_k,
            )
            recall_history.append(monitor_recall)
            if best_recall is None or monitor_recall > best_recall + 1e-12:
                best_recall = monitor_recall
                best_epoch = epoch
                best_state = deepcopy(model.state_dict())
                stale_epochs = 0
            else:
                stale_epochs += 1
                if early_stopping and stale_epochs >= early_stopping_patience:
                    break

    if monitor_emb_left is not None and early_stopping:
        model.load_state_dict(best_state)

    model.eval()
    audit = {
        "train_triplets_or_groups": len(positive_samples),
        "hard_negatives_per_pos": top_m_neg,
        "initial_loss": round(loss_history[0], 6) if loss_history else None,
        "final_loss": round(loss_history[-1], 6) if loss_history else None,
        "epochs": epochs_run,
        "hidden_dim": hidden_dim,
        "dropout": dropout,
        "lr": lr,
        "weight_decay": weight_decay,
        "temperature": temperature,
        "lambda_reg": lambda_reg,
        "early_stopping_patience": early_stopping_patience,
        "dynamic_negatives": dynamic_negatives,
        "use_residual": use_residual,
        "negative_pool_mode": pool_mode,
        "negative_pool_left_size": int(len(pool_left)),
        "negative_pool_right_size": int(len(pool_right)),
        "fn_filter_quantile": fn_filter_quantile,
        "fn_filter_quantile_applied_in_dynamic_and_fixed": fn_filter_quantile is not None,
        "fn_debiased": fn_debiased,
        "skipped_insufficient_neg_groups": skipped_insufficient_neg_groups,
        "early_stopping": early_stopping,
        "best_epoch": best_epoch if early_stopping and monitor_emb_left is not None else None,
        "train_cal_r10_epoch0": round(epoch0_recall, 4) if epoch0_recall is not None else None,
        "train_cal_r10_best": round(best_recall, 4) if best_recall is not None else None,
        "train_cal_r10_history": [round(value, 4) for value in recall_history],
        "seed": seed,
    }
    return model, audit


@torch.no_grad()
def apply_calibrator(model: ResidualCalibratorV2, emb: np.ndarray, device: str = "cpu") -> np.ndarray:
    model.eval()
    x = torch.tensor(emb, dtype=torch.float32, device=device)
    out = model(x).cpu().numpy().astype(np.float32)
    return out


def generate_candidates(
    raw_left: np.ndarray,
    raw_right: np.ndarray,
    cal_left: np.ndarray,
    cal_right: np.ndarray,
    top_k: int = 10,
    similarity_gap: float = 1.2,
    use_calibrated: bool = True,
) -> list[CandidateRecord]:
    """
    精确相似度检索与缺口过滤：
    C_i(k, r) = {(i, j) : j in TopK_k(i), s_ij >= 1 - r}
    同时记录 raw_cos、cal_cos、排序名次及相对该左对象 Top-1 的间隔（margin）。
    """
    raw_sim = raw_left @ raw_right.T
    cal_sim = cal_left @ cal_right.T
    rank_sim = cal_sim if use_calibrated else raw_sim
    min_sim = 1.0 - similarity_gap

    n_left, n_right = rank_sim.shape
    k = min(top_k, n_right)
    cands: list[CandidateRecord] = []

    for i in range(n_left):
        row = rank_sim[i]
        order = np.argsort(-row, kind="mergesort")[:k]
        top1_score = float(row[order[0]]) if len(order) > 0 else 0.0
        for r_pos, j in enumerate(order):
            s = float(row[j])
            if s < min_sim:
                continue
            cands.append(
                CandidateRecord(
                    left_idx=int(i),
                    right_idx=int(j),
                    rank=int(r_pos),
                    raw_cos=float(raw_sim[i, j]),
                    cal_cos=float(cal_sim[i, j]),
                    cal_margin_to_top1=float(top1_score - s),
                )
            )
    return cands
