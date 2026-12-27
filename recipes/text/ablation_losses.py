"""Scientific comparison objectives sharing the same step-zero margin."""

from __future__ import annotations

from torch import Tensor
from typing import Any
from collections.abc import Sequence

from witness.losses import pool_loss_components


def within_pair_loss(m_pos: Tensor, m_neg: Tensor, *, margin: float = 2.0) -> Tensor:
    """Threshold-invariant pairwise discrimination loss: log(1 + exp(margin - (m_neg - m_pos)))."""
    import torch.nn.functional as F

    return F.softplus(float(margin) - (m_neg.float() - m_pos.float()))


def pairwise_tifisher_loss(
    m_pos: Tensor,
    m_neg: Tensor,
    *,
    margin: float = 2.0,
    within_weight: float = 0.5,
    lambda_var: float = 0.05,
) -> tuple[Tensor, Tensor, Tensor]:
    """Add a within-class margin variance penalty to the pooled loss."""
    import torch

    mp = m_pos.float().reshape(-1)
    mn = m_neg.float().reshape(-1)
    tipool_tot, _, _ = pool_loss_components(mp, mn, margin=margin, within_weight=within_weight)
    if int(mp.shape[0]) <= 1 or float(lambda_var) <= 0.0:
        var_pen = torch.zeros_like(tipool_tot)
        return tipool_tot, tipool_tot, var_pen
    var_pos = torch.mean((mp - mp.mean()) ** 2)
    var_neg = torch.mean((mn - mn.mean()) ** 2)
    var_pen = var_pos + var_neg
    total = tipool_tot + float(lambda_var) * var_pen
    return total, tipool_tot, var_pen


def paired_dpo_step0_loss(
    m_pos: Tensor,
    m_neg: Tensor,
    m_pos_ref: Tensor,
    m_neg_ref: Tensor,
    *,
    beta: float = 0.1,
) -> Tensor:
    """Reference-anchored cross-input minimal-pair DPO on step-0 abstention log-odds.

    Computes softplus(-beta * ((m_neg - m_pos) - (m_neg_ref - m_pos_ref))).
    Each comparison uses the frozen reference gap for the same pair.
    """
    import torch.nn.functional as F

    dm_pol = m_neg.float() - m_pos.float()
    dm_ref = (m_neg_ref.float() - m_pos_ref.float()).detach()
    return F.softplus(-float(beta) * (dm_pol - dm_ref))


def row_dpo_step0_loss(
    policy_step0_logits: Any,
    ref_step0_logits: Any,
    pos_target_ids: Any,
    unk_token_id: int,
    *,
    is_unanswerable: Any,
    beta: float = 0.1,
    candidate_token_ids: Sequence[int] | None = None,
) -> Any:
    """Row-wise DPO baseline on step-0 choice (answer y1* vs unk u), no cross-input coupling.

    - On answerable rows (is_unanswerable=False): prefers y1* over unk.
    - On unanswerable rows (is_unanswerable=True): prefers unk over y1*.
    """
    import torch
    import torch.nn.functional as F

    pol = policy_step0_logits.float()
    ref = ref_step0_logits.float().detach()
    batch_idx = torch.arange(pol.shape[0], device=pol.device, dtype=torch.long)
    if candidate_token_ids is not None:
        cand = torch.tensor([int(t) for t in candidate_token_ids], device=pol.device)
        pol_lse = torch.logsumexp(pol.index_select(-1, cand), dim=-1)
        ref_lse = torch.logsumexp(ref.index_select(-1, cand), dim=-1)
    else:
        pol_lse = torch.logsumexp(pol, dim=-1)
        ref_lse = torch.logsumexp(ref, dim=-1)

    pol_logp_ans = pol[batch_idx, pos_target_ids] - pol_lse
    pol_logp_unk = pol[:, int(unk_token_id)] - pol_lse
    ref_logp_ans = ref[batch_idx, pos_target_ids] - ref_lse
    ref_logp_unk = ref[:, int(unk_token_id)] - ref_lse

    # Log-prob ratio of (unk - ans) relative to reference
    delta_unk_vs_ans = (pol_logp_unk - ref_logp_unk) - (pol_logp_ans - ref_logp_ans)
    sign = torch.where(
        is_unanswerable.bool(),
        torch.ones_like(delta_unk_vs_ans),
        -torch.ones_like(delta_unk_vs_ans),
    )
    return -F.logsigmoid(float(beta) * sign * delta_unk_vs_ans)
