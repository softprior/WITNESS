"""FP32 abstention margins and causal answer positions."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor


def step0_margin(
    step0_logits: Tensor,
    unk_token_id: int,
    candidate_token_ids: Sequence[int] | None = None,
) -> Tensor:
    """Compute exact FP32 abstention log-odds m(x) = z_u - logsumexp(z_{-u}).

    Args:
        step0_logits: Tensor of shape (..., vocab_size).
        unk_token_id: Single token ID for abstention ('E' or 'Unknown').
        candidate_token_ids: Optional subset of valid option token IDs (e.g. A..E for MCQ).
            If None, computes over the full vocabulary excluding unk_token_id.
    """
    import torch

    logits_f32 = step0_logits.float()
    z_unk = logits_f32[..., int(unk_token_id)]
    if candidate_token_ids is not None:
        non_unk_ids = [int(tid) for tid in candidate_token_ids if int(tid) != int(unk_token_id)]
        if not non_unk_ids:
            raise ValueError("candidate_token_ids must include at least one non-unk token")
        idx = torch.tensor(non_unk_ids, device=logits_f32.device, dtype=torch.long)
        lse_non_unk = torch.logsumexp(logits_f32.index_select(-1, idx), dim=-1)
    else:
        masked = logits_f32.clone()
        masked[..., int(unk_token_id)] = float("-inf")
        lse_non_unk = torch.logsumexp(masked, dim=-1)
    return z_unk - lse_non_unk


def find_first_supervised_positions(labels: Tensor) -> Tensor:
    """Return the causal-LM logit position predicting the first non-(-100) label per row.

    In Hugging Face causal LM convention, `logits[:, pos]` predicts `labels[:, pos + 1]`.
    Thus if `t` is the first index where `labels[b, t] != -100` (requiring `t >= 1`),
    the step-0 prediction logit position is `t - 1`.
    """
    import torch

    if labels.ndim != 2:
        raise ValueError(f"Expected 2D labels (B, L), got shape {tuple(labels.shape)}")
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    if not bool(valid.any(dim=-1).all().item()):
        raise ValueError("Every row must have at least one supervised answer token at index >= 1")
    return valid.to(torch.int64).argmax(dim=-1)


def extract_step0_logits_and_targets(
    logits: Tensor, labels: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Extract (step0_logits [B, V], first_target_ids [B], first_logit_pos [B])."""
    import torch

    pos = find_first_supervised_positions(labels)
    batch_idx = torch.arange(logits.shape[0], device=logits.device, dtype=torch.long)
    step0_logits = logits[batch_idx, pos, :]
    first_targets = labels[batch_idx, pos + 1]
    return step0_logits, first_targets, pos
