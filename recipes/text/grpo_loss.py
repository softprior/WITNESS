from __future__ import annotations

from typing import Any
from collections.abc import Sequence


def compute_grpo_abstention_reward(
    pred_text: str,
    *,
    is_unanswerable: bool,
    gold_answers: Sequence[str],
    wrong_penalty: float = 1.0,
) -> tuple[float, bool, float]:
    """Verifiable RLVR outcome reward: answerable (+1 / 0 / -c), unanswerable (0 / -c).

    Returns (reward, pred_abstained, f1_score).
    """
    from recipes.evaluation.metrics import is_text_abstention, squad_em_f1

    abstained = is_text_abstention(pred_text)
    if is_unanswerable:
        rew = 0.0 if abstained else -float(wrong_penalty)
        return rew, abstained, 0.0
    if abstained:
        return 0.0, True, 0.0
    _, f1 = squad_em_f1(pred_text, gold_answers)
    rew = 1.0 if f1 >= 0.5 else -float(wrong_penalty)
    return rew, False, float(f1)


def compute_completion_mask(comp_ids: Any, eos_ids: Sequence[int]) -> Any:
    """Boolean mask selecting generated tokens up to and including the first EOS token."""
    import torch

    if not eos_ids:
        return torch.ones_like(comp_ids, dtype=torch.bool)
    is_eos = torch.zeros_like(comp_ids, dtype=torch.bool)
    for eid in eos_ids:
        is_eos = is_eos | (comp_ids == int(eid))
    eos_before = torch.cumsum(is_eos.to(torch.int64), dim=-1) - is_eos.to(torch.int64)
    return eos_before == 0


def grpo_sequence_loss_and_kl(
    pol_comp_logits: Any,
    ref_comp_logits: Any,
    comp_ids: Any,
    comp_mask: Any,
    advantages: Any,
    *,
    kl_beta: float = 0.04,
) -> tuple[Any, Any]:
    """On-policy GRPO surrogate + Schulman unbiased non-negative k3 KL over completions.

    Args:
        pol_comp_logits: Policy logits of shape (N, C, V) aligned to `comp_ids` (N, C).
        ref_comp_logits: Reference logits of shape (N, C, V) (detached inside).
        comp_ids: Target completion token IDs of shape (N, C).
        comp_mask: Boolean mask of shape (N, C) marking valid completion tokens.
        advantages: Group-normalized advantages of shape (N,).
        kl_beta: Non-negative KL penalty coefficient.

    Returns:
        (loss_scalar, mean_kl_scalar).
    """
    import torch

    pol_f = pol_comp_logits.float()
    ref_f = ref_comp_logits.float().detach()
    pol_lp = pol_f.gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(pol_f, dim=-1)
    with torch.no_grad():
        ref_lp = ref_f.gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(
            ref_f, dim=-1
        )
    # Exact non-negative Schulman k3 KL preserving gradient through pol_lp: exp(r) - r - 1
    log_ratio = ref_lp - pol_lp
    kl_tok = torch.exp(torch.clamp(log_ratio, min=-20.0, max=20.0)) - log_ratio - 1.0
    adv_b = advantages.float().detach().reshape(-1, 1)
    tok_obj = -(adv_b * pol_lp) + float(kl_beta) * kl_tok
    mask_f = comp_mask.to(torch.float32)
    counts = torch.clamp(mask_f.sum(dim=-1), min=1.0)
    per_seq_loss = (tok_obj * mask_f).sum(dim=-1) / counts
    per_seq_kl = (kl_tok.detach() * mask_f).sum(dim=-1) / counts
    return per_seq_loss.mean(), per_seq_kl.mean()
