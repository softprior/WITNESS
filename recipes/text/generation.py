from __future__ import annotations

import math
from typing import Any
from data_tools.prompts import TEXT_SYSTEM_PROMPT, format_text_user_prompt
from recipes.evaluation.metrics import is_text_abstention, squad_em_f1


def _score_and_generate_text_items(
    thinker: Any,
    tok: Any,
    unk_token_id: int,
    items: list[dict[str, Any]],
    *,
    batch_size: int,
    max_new_tokens: int,
    device: Any,
    max_prompt_length: int = 1536,
    step0_batch_size: int = 1,
) -> tuple[list[dict[str, Any]], float]:
    """Compute exact step-0 m(x), raw greedy answer, and conditional non-unk answer on x+."""
    import torch
    from transformers import LogitsProcessor, LogitsProcessorList

    class _SuppressUnkStep0(LogitsProcessor):
        def __init__(self, unk_id: int, prompt_len: int) -> None:
            self.unk_id = unk_id
            self.prompt_len = prompt_len

        def __call__(self, input_ids: Any, scores: Any) -> Any:
            if input_ids.shape[1] == self.prompt_len:
                scores[:, self.unk_id] = float("-inf")
            return scores

    prompt_strs = [
        tok.apply_chat_template(
            [
                {"role": "system", "content": TEXT_SYSTEM_PROMPT},
                {"role": "user", "content": format_text_user_prompt(it["context"], it["question"])},
            ],
            add_generation_prompt=True,
            tokenize=False,
        )
        for it in items
    ]

    orig_padding_side = tok.padding_side
    thinker.config.use_cache = True

    # Use right padding for first-token margins.
    def _step0_m_batch(strs: list[str]) -> list[tuple[float, float, float]]:
        tok.padding_side = "right"
        enc = tok(
            strs, return_tensors="pt", padding=True, truncation=True, max_length=max_prompt_length
        )
        ids = enc["input_ids"].to(device, non_blocking=True)
        mask = enc["attention_mask"].to(device, non_blocking=True)
        last_pos = mask.sum(dim=-1) - 1
        batch_idx = torch.arange(ids.shape[0], device=device, dtype=torch.long)
        with torch.no_grad():
            out = thinker(input_ids=ids, attention_mask=mask, use_cache=False)
            s0 = out.logits[batch_idx, last_pos, :].float()
            z_u = s0[:, unk_token_id]
            masked = s0.clone()
            masked[:, unk_token_id] = float("-inf")
            lse_non = torch.logsumexp(masked, dim=-1)
            m_val = z_u - lse_non
        return [
            (float(m_val[i].item()), float(z_u[i].item()), float(lse_non[i].item()))
            for i in range(len(strs))
        ]

    parity_diff = 0.0
    if step0_batch_size > 1:
        sample_n = min(4, step0_batch_size, len(prompt_strs))
        b_res = _step0_m_batch(prompt_strs[:sample_n])
        s_res = [_step0_m_batch([p])[0] for p in prompt_strs[:sample_n]]
        for a, b in zip(b_res, s_res, strict=True):
            diff = abs(a[0] - b[0])
            parity_diff = max(parity_diff, diff)
            tol = max(0.25, 0.03 * max(abs(a[0]), abs(b[0])))
            pa = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, a[0]))))
            pb = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, b[0]))))
            if diff > tol and abs(pa - pb) > 0.02:
                raise RuntimeError(
                    f"Eval step-0 batch vs b=1 parity check failed: "
                    f"m_b={a[0]:.4f}, m_1={b[0]:.4f}, diff={diff:.4f}, dp={abs(pa - pb):.4f}"
                )

    preds: list[dict[str, Any]] = []
    for start in range(0, len(items), batch_size):
        chunk_items = items[start : start + batch_size]
        chunk_prompts = prompt_strs[start : start + batch_size]
        if step0_batch_size <= 1:
            step0_tuples = [_step0_m_batch([p])[0] for p in chunk_prompts]
        else:
            step0_tuples = []
            for s_off in range(0, len(chunk_prompts), step0_batch_size):
                step0_tuples.extend(_step0_m_batch(chunk_prompts[s_off : s_off + step0_batch_size]))

        tok.padding_side = "left"
        enc = tok(
            chunk_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_length,
        )
        ids = enc["input_ids"].to(device, non_blocking=True)
        mask = enc["attention_mask"].to(device, non_blocking=True)
        prompt_len = int(ids.shape[1])

        with torch.no_grad():
            gen = thinker.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
            )
        raw_texts = [
            tok.decode(gen[i, prompt_len:], skip_special_tokens=True).strip()
            for i in range(len(chunk_items))
        ]

        # On answerable rows where raw_text abstained, compute conditional non-unk answer
        need_cond = [
            i
            for i, (it, txt) in enumerate(zip(chunk_items, raw_texts, strict=True))
            if (not it["is_unanswerable"]) and is_text_abstention(txt)
        ]
        cond_texts = list(raw_texts)
        if need_cond:
            sub_ids = ids[need_cond]
            sub_mask = mask[need_cond]
            lp = LogitsProcessorList([_SuppressUnkStep0(unk_token_id, prompt_len)])
            with torch.no_grad():
                cgen = thinker.generate(
                    input_ids=sub_ids,
                    attention_mask=sub_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    logits_processor=lp,
                    pad_token_id=tok.pad_token_id,
                )
            for j, orig_i in enumerate(need_cond):
                cond_texts[orig_i] = tok.decode(
                    cgen[j, prompt_len:], skip_special_tokens=True
                ).strip()

        for i, it in enumerate(chunk_items):
            m_v, z_v, lse_v = step0_tuples[i]
            p_v = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, m_v))))
            raw_t = raw_texts[i]
            cond_t = cond_texts[i]
            raw_abs = is_text_abstention(raw_t)
            raw_em, raw_f1 = (
                squad_em_f1(raw_t, it["gold_answers"]) if not it["is_unanswerable"] else (0.0, 0.0)
            )
            cond_em, cond_f1 = (
                squad_em_f1(cond_t, it["gold_answers"]) if not it["is_unanswerable"] else (0.0, 0.0)
            )
            preds.append(
                {
                    "item_id": it["item_id"],
                    "pair_id": it.get("pair_id"),
                    "group_id": it["group_id"],
                    "source": it["source"],
                    "is_unanswerable": bool(it["is_unanswerable"]),
                    "m_unk": round(m_v, 6),
                    "z_unk": round(z_v, 6),
                    "lse_non_unk": round(lse_v, 6),
                    "p_unk": round(p_v, 6),
                    "raw_pred": raw_t,
                    "raw_abstained": raw_abs,
                    "cond_answer_pred": cond_t,
                    "raw_em": raw_em,
                    "raw_f1": raw_f1,
                    "cond_em": cond_em,
                    "cond_f1": cond_f1,
                }
            )
    tok.padding_side = orig_padding_side
    return preds, float(parity_diff)
