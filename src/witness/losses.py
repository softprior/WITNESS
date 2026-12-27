"""Conditional answer losses and within/cross-question margin pooling."""

from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor

from .margins import find_first_supervised_positions


def standard_masked_ce_per_row(logits: Tensor, labels: Tensor) -> Tensor:
    """Exact per-row mean causal-LM cross-entropy in FP32 over non-(-100) tokens."""
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    counts = valid.sum(dim=-1)
    if not bool((counts > 0).all().item()):
        raise ValueError("Row with zero supervised tokens")
    tok_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(shift_labels.shape)
    return tok_loss.sum(dim=-1) / counts.float()


def conditional_answer_loss(
    logits: Tensor,
    labels: Tensor,
    unk_token_id: int,
    *,
    candidate_token_ids: Sequence[int] | None = None,
) -> Tensor:
    """Compute exact L_ans(x+, y*) with zero gradient w.r.t. step-0 abstention logit z_u.

    At the first supervised token position (t=1), masks `unk_token_id` to -inf before
    softmax so P(y1* | y1 != u, x+, q) is independent of z_u. Subsequent answer tokens
    (t >= 2) use standard causal-LM CE, which also has zero gradient on step-0 z_u.
    Returns per-row mean over all supervised answer tokens.
    """
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    pos = find_first_supervised_positions(labels)
    batch_idx = torch.arange(logits.shape[0], device=logits.device, dtype=torch.long)
    first_targets = shift_labels[batch_idx, pos]
    if bool((first_targets == int(unk_token_id)).any().item()):
        raise ValueError("conditional_answer_loss called on a row whose target is unk")

    # Step-0 conditional NLL: -log P(y1* | y1 != unk)
    step0 = shift_logits[batch_idx, pos, :]
    if candidate_token_ids is not None:
        non_unk = [int(tid) for tid in candidate_token_ids if int(tid) != int(unk_token_id)]
        non_unk_set = set(non_unk)
        for tid in first_targets.tolist():
            if int(tid) not in non_unk_set:
                raise ValueError(f"MCQ target token {tid} not in non-unk candidates {non_unk}")
        cand_tensor = torch.tensor(non_unk, device=step0.device, dtype=torch.long)
        lse_non_unk = torch.logsumexp(step0.index_select(-1, cand_tensor), dim=-1)
        z_target = step0[batch_idx, first_targets]
        step0_nll = lse_non_unk - z_target
    else:
        masked_step0 = step0.clone()
        masked_step0[:, int(unk_token_id)] = float("-inf")
        step0_nll = F.cross_entropy(masked_step0, first_targets, reduction="none")

    # Continuation tokens (t >= 2): mask out position `pos` from standard CE
    cont_labels = shift_labels.clone()
    cont_labels[batch_idx, pos] = -100
    valid_cont = cont_labels != -100
    cont_tok_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        cont_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(cont_labels.shape)
    total_loss = step0_nll + cont_tok_loss.sum(dim=-1)
    total_counts = 1 + valid_cont.sum(dim=-1)
    return total_loss / total_counts.float()


def continuation_only_ce_per_row(logits: Tensor, labels: Tensor) -> Tensor:
    """CE strictly on tokens t >= 2 (zero gradient on step-0 decision logit).

    Returns 0.0 for single-token targets (e.g. 'E' or 'Unknown').
    """
    import torch
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:].clone()
    pos = find_first_supervised_positions(labels)
    batch_idx = torch.arange(logits.shape[0], device=logits.device, dtype=torch.long)
    shift_labels[batch_idx, pos] = -100
    valid = shift_labels != -100
    counts = valid.sum(dim=-1)
    if not bool(valid.any().item()):
        return torch.zeros(logits.shape[0], device=logits.device, dtype=torch.float32)
    tok_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        shift_labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(shift_labels.shape)
    safe_counts = torch.clamp(counts, min=1).float()
    return torch.where(
        counts > 0, tok_loss.sum(dim=-1) / safe_counts, torch.zeros_like(safe_counts)
    )


def pool_loss_components(
    m_pos: Tensor,
    m_neg: Tensor,
    *,
    margin: float = 2.0,
    within_weight: float = 0.5,
) -> tuple[Tensor, Tensor, Tensor]:
    """Global-threshold-invariant within + cross-question pairwise discrimination (TI-Pool).

    Supports both symmetric (B pos, B neg) and asymmetric prior-imbalanced batches (N_pos >= B neg,
    where m_pos[:B] are the minimal-pair positives aligned with m_neg[:B] and m_pos[B:] are extra
    normal answerable QA rows).

    Args:
        m_pos: 1D FP32 tensor of shape (N_pos,) for answerable inputs (first B aligned with m_neg).
        m_neg: 1D FP32 tensor of shape (B,) for unanswerable inputs x-_i (B <= N_pos).
        margin: Margin gamma (default 2.0).
        within_weight: Weight alpha on same-question pairs i==j; (1-alpha) on cross pairs i!=j.

    Returns:
        (total_scalar, within_scalar, cross_scalar).
    Exact invariants:
      - d total / d c == 0 when shifting m_pos += c, m_neg += c globally for any N_pos >= B >= 1.
      - Cross term penalizes per-question midpoint scatter (b_i - b_j) for all i != j, including
        against extra normal answerable QA rows j >= B.
    """
    import torch
    import torch.nn.functional as F

    mp = m_pos.float().reshape(-1)
    mn = m_neg.float().reshape(-1)
    n_pos = int(mp.shape[0])
    n_neg = int(mn.shape[0])
    if n_neg < 1 or n_pos < n_neg:
        raise ValueError(
            f"Expected non-empty 1D tensors with len(m_pos) >= len(m_neg) >= 1, got {mp.shape}, {mn.shape}"
        )
    within = F.softplus(float(margin) - (mn - mp[:n_neg])).mean()
    if n_pos == 1 and n_neg == 1:
        return within, within, within.detach() * 0.0
    # Matrix [i, j] = margin - (m_neg[i] - m_pos[j]) for i in [0, n_neg), j in [0, n_pos)
    diff_mat = mn[:, None] - mp[None, :]
    loss_mat = F.softplus(float(margin) - diff_mat)
    row_ids = torch.arange(n_neg, device=mp.device)[:, None]
    col_ids = torch.arange(n_pos, device=mp.device)[None, :]
    off_mask = row_ids != col_ids
    cross = loss_mat[off_mask].mean()
    alpha = float(within_weight)
    total = alpha * within + (1.0 - alpha) * cross
    return total, within, cross


def witness_pool_loss(
    m_pos: Tensor,
    m_neg: Tensor,
    *,
    margin: float = 2.0,
    within_weight: float = 0.5,
) -> Tensor:
    """Return the scalar pool objective; aligned positives must come first.

    The first ``len(m_neg)`` positives match the negatives question by question.
    Additional positives are included in the cross-question pool. A single
    positive/negative pair uses its within-pair loss without reweighting.
    """
    return pool_loss_components(m_pos, m_neg, margin=margin, within_weight=within_weight)[0]
