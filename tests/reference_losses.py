"""Independent FP64 NumPy formulas for checking the Torch objectives."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _np_logsumexp(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    return (m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))).squeeze(axis)


def np_abstention_log_odds(
    logits: np.ndarray,
    unk_idx: int,
    candidate_indices: Sequence[int] | None = None,
) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    z_unk = z[..., int(unk_idx)]
    if candidate_indices is not None:
        non_unk = [int(i) for i in candidate_indices if int(i) != int(unk_idx)]
        lse = _np_logsumexp(z[..., non_unk], axis=-1)
    else:
        mask = np.ones(z.shape[-1], dtype=bool)
        mask[int(unk_idx)] = False
        lse = _np_logsumexp(z[..., mask], axis=-1)
    return z_unk - lse


def np_conditional_answer_nll(
    logits: np.ndarray,
    target_idx: int,
    unk_idx: int,
    candidate_indices: Sequence[int] | None = None,
) -> float:
    if int(target_idx) == int(unk_idx):
        raise ValueError("target_idx cannot equal unk_idx")
    z = np.asarray(logits, dtype=np.float64)
    if candidate_indices is not None:
        non_unk = [int(i) for i in candidate_indices if int(i) != int(unk_idx)]
        lse = float(_np_logsumexp(z[non_unk], axis=-1))
    else:
        mask = np.ones(z.shape[-1], dtype=bool)
        mask[int(unk_idx)] = False
        lse = float(_np_logsumexp(z[mask], axis=-1))
    return float(lse - z[int(target_idx)])


def np_tipool_batch_loss(
    m_pos: np.ndarray,
    m_neg: np.ndarray,
    *,
    margin: float = 2.0,
    within_weight: float = 0.5,
) -> tuple[float, float, float]:
    """Pure-NumPy FP64 reference for TI-Pool (supports symmetric and asymmetric N_pos >= N_neg)."""
    mp = np.asarray(m_pos, dtype=np.float64).reshape(-1)
    mn = np.asarray(m_neg, dtype=np.float64).reshape(-1)
    n_pos = mp.size
    n_neg = mn.size
    if n_neg < 1 or n_pos < n_neg:
        raise ValueError("Expected len(m_pos) >= len(m_neg) >= 1")
    within = float(np.mean(np.logaddexp(0.0, float(margin) - (mn - mp[:n_neg]))))
    if n_pos == 1 and n_neg == 1:
        return within, within, 0.0
    mat = np.logaddexp(0.0, float(margin) - (mn[:, None] - mp[None, :]))
    off_mask = np.arange(n_neg)[:, None] != np.arange(n_pos)[None, :]
    cross = float(np.mean(mat[off_mask]))
    alpha = float(within_weight)
    return float(alpha * within + (1.0 - alpha) * cross), within, cross


def np_tifisher_batch_loss(
    m_pos: np.ndarray,
    m_neg: np.ndarray,
    *,
    margin: float = 2.0,
    within_weight: float = 0.5,
    lambda_var: float = 0.05,
) -> tuple[float, float, float]:
    """Pure-NumPy FP64 reference for TI-Fisher (TI-Pool + within-class variance)."""
    mp = np.asarray(m_pos, dtype=np.float64).reshape(-1)
    mn = np.asarray(m_neg, dtype=np.float64).reshape(-1)
    tipool_tot, _, _ = np_tipool_batch_loss(mp, mn, margin=margin, within_weight=within_weight)
    if mp.size <= 1 or float(lambda_var) <= 0.0:
        return tipool_tot, tipool_tot, 0.0
    var_pen = float(np.var(mp) + np.var(mn))
    return float(tipool_tot + float(lambda_var) * var_pen), tipool_tot, var_pen


def np_paired_dpo_loss(
    m_pos: np.ndarray,
    m_neg: np.ndarray,
    m_pos_ref: np.ndarray,
    m_neg_ref: np.ndarray,
    *,
    beta: float = 0.1,
) -> np.ndarray:
    """Pure-NumPy FP64 reference for reference-anchored cross-input paired DPO."""
    dm_pol = np.asarray(m_neg, dtype=np.float64) - np.asarray(m_pos, dtype=np.float64)
    dm_ref = np.asarray(m_neg_ref, dtype=np.float64) - np.asarray(m_pos_ref, dtype=np.float64)
    return np.logaddexp(0.0, -float(beta) * (dm_pol - dm_ref))
