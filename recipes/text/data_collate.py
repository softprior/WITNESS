from __future__ import annotations

import math
from typing import Any
from data_tools.prompts import TEXT_SYSTEM_PROMPT, format_text_user_prompt
from witness.margins import (
    extract_step0_logits_and_targets,
    step0_margin as compute_abstention_log_odds,
)


def _encode_chat_prompt_only(
    tok: Any, context: str, question: str, *, max_length: int = 1280
) -> list[int]:
    """Encode prompt tokens up to assistant generation cue for GRPO rollouts."""
    prompt_msgs = [
        {"role": "system", "content": TEXT_SYSTEM_PROMPT},
        {"role": "user", "content": format_text_user_prompt(context, question)},
    ]
    prompt_str = tok.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=False)
    prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
    if len(prompt_ids) > max_length:
        overflow = len(prompt_ids) - max_length
        trimmed = context[: max(200, len(context) - overflow * 4)]
        if trimmed == context:
            raise ValueError("Prompt cannot fit after context-only truncation")
        return _encode_chat_prompt_only(tok, trimmed, question, max_length=max_length)
    return prompt_ids


def _collate_left_pad_prompts(
    prompt_seqs: list[list[int]], pad_token_id: int, device: Any
) -> tuple[Any, Any]:
    import torch

    max_len = max(len(s) for s in prompt_seqs)
    bsz = len(prompt_seqs)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    for i, s in enumerate(prompt_seqs):
        n = len(s)
        input_ids[i, max_len - n :] = torch.tensor(s, dtype=torch.long)
        attention_mask[i, max_len - n :] = 1
    return input_ids.to(device, non_blocking=True), attention_mask.to(device, non_blocking=True)


def _encode_chat_pair(
    tok: Any, context: str, question: str, target_text: str, *, max_length: int = 1536
) -> tuple[list[int], list[int]]:
    prompt_msgs = [
        {"role": "system", "content": TEXT_SYSTEM_PROMPT},
        {"role": "user", "content": format_text_user_prompt(context, question)},
    ]
    full_msgs = [*prompt_msgs, {"role": "assistant", "content": target_text}]
    prompt_str = tok.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=False)
    full_str = tok.apply_chat_template(full_msgs, add_generation_prompt=False, tokenize=False)
    prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
    full_ids = tok.encode(full_str, add_special_tokens=False)
    if len(full_ids) <= len(prompt_ids) or len(full_ids) > max_length:
        # Truncate context only if ever exceeding max_length (none expected for <=3200 chars)
        if len(full_ids) > max_length:
            overflow = len(full_ids) - max_length
            trimmed_ctx = context[: max(200, len(context) - overflow * 4)]
            if trimmed_ctx == context:
                raise ValueError("Target cannot fit after context-only truncation")
            return _encode_chat_pair(tok, trimmed_ctx, question, target_text, max_length=max_length)
        raise ValueError("Empty answer tokens after chat template tokenization")
    labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids) :]
    return full_ids, labels


def _collate_right_pad(
    items: list[tuple[list[int], list[int]]], pad_token_id: int, device: Any
) -> tuple[Any, Any, Any]:
    import torch

    max_len = max(len(ids) for ids, _ in items)
    bsz = len(items)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, (ids, lbs) in enumerate(items):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(lbs, dtype=torch.long)
    return (
        input_ids.to(device, non_blocking=True),
        attention_mask.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
    )


def _verify_batch_parity(
    thinker: Any,
    items: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    unk_token_id: int,
    device: Any,
) -> float:
    """Verify batched right-padded step-0 m(x) matches batch=1 unpadded m(x)."""
    import torch

    was_training = thinker.training
    thinker.eval()
    try:
        with torch.no_grad():
            ids_b, mask_b, lbs_b = _collate_right_pad(items, pad_token_id, device)
            out_b = thinker(input_ids=ids_b, attention_mask=mask_b, use_cache=False)
            step0_b, _, _ = extract_step0_logits_and_targets(out_b.logits, lbs_b)
            m_b = compute_abstention_log_odds(step0_b, unk_token_id).cpu().tolist()

            m_single: list[float] = []
            for it in items:
                ids_1, mask_1, lbs_1 = _collate_right_pad([it], pad_token_id, device)
                out_1 = thinker(input_ids=ids_1, attention_mask=mask_1, use_cache=False)
                step0_1, _, _ = extract_step0_logits_and_targets(out_1.logits, lbs_1)
                m_single.append(float(compute_abstention_log_odds(step0_1, unk_token_id).item()))
        max_diff = 0.0
        for a, b in zip(m_b, m_single, strict=True):
            diff = abs(a - b)
            max_diff = max(max_diff, diff)
            tol = max(0.25, 0.03 * max(abs(a), abs(b)))
            pa = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, a))))
            pb = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, b))))
            if diff > tol and abs(pa - pb) > 0.02:
                raise RuntimeError(
                    f"Batch vs batch=1 step-0 m(x) parity check failed: "
                    f"m_b={a:.4f}, m_1={b:.4f}, diff={diff:.4f}, dp={abs(pa - pb):.4f}"
                )
        return float(max_diff)
    finally:
        if was_training:
            thinker.train()
