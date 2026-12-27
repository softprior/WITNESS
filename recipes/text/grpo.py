"""Sample grouped completions and update the adapter against a frozen reference."""

from __future__ import annotations

from typing import Any
import torch
from recipes.text.data_collate import _collate_left_pad_prompts
from .grpo_loss import (
    compute_completion_mask,
    compute_grpo_abstention_reward,
    grpo_sequence_loss_and_kl,
)


def backward_grpo_step(step_batch, encoded_pairs, *, model, thinker, tok, device, args, eos_ids):
    micro_pairs = args.micro_batch_pairs
    grad_accum = len(step_batch) // micro_pairs
    loss_total_val = 0.0
    g_size = int(args.grpo_group_size)
    rollout_chunks: list[tuple[Any, Any, Any, Any, Any, int]] = []
    rew_sum = 0.0
    rew_cnt = 0
    kl_sum = 0.0
    model.eval()
    thinker.config.use_cache = True
    with torch.no_grad():
        for m_idx in range(grad_accum):
            p_indices = step_batch[m_idx * micro_pairs : (m_idx + 1) * micro_pairs]
            prompt_seqs: list[list[int]] = []
            meta: list[tuple[bool, list[str]]] = []
            for p_i in p_indices:
                ep_rec = encoded_pairs[p_i]
                prompt_seqs.append(ep_rec["pos_prompt_ids"])
                meta.append((False, ep_rec["gold_answers"]))
                prompt_seqs.append(ep_rec["neg_prompt_ids"])
                meta.append((True, []))
            p_ids, p_mask = _collate_left_pad_prompts(prompt_seqs, tok.pad_token_id, device)
            p_len = int(p_ids.shape[1])
            gen_out = thinker.generate(
                input_ids=p_ids,
                attention_mask=p_mask,
                max_new_tokens=int(args.grpo_max_new_tokens),
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                num_return_sequences=g_size,
                use_cache=True,
                pad_token_id=tok.pad_token_id,
                eos_token_id=eos_ids if len(eos_ids) > 1 else (eos_ids[0] if eos_ids else None),
            )
            if int(gen_out.shape[1]) <= p_len:
                raise RuntimeError("GRPO generate produced zero completion tokens")
            comp_ids = gen_out[:, p_len:]
            comp_mask = compute_completion_mask(comp_ids, eos_ids)
            full_mask = torch.cat(
                [p_mask.repeat_interleave(g_size, dim=0), comp_mask.to(p_mask.dtype)], dim=1
            )
            rewards_list: list[float] = []
            for r_i in range(int(comp_ids.shape[0])):
                is_unans, golds = meta[r_i // g_size]
                valid_cids = comp_ids[r_i][comp_mask[r_i]].tolist()
                pred_txt = tok.decode(valid_cids, skip_special_tokens=True).strip()
                rew, _, _ = compute_grpo_abstention_reward(
                    pred_txt,
                    is_unanswerable=is_unans,
                    gold_answers=golds,
                    wrong_penalty=float(args.grpo_wrong_penalty),
                )
                rewards_list.append(rew)
            rew_t = torch.tensor(rewards_list, dtype=torch.float32)
            rew_sum += float(rew_t.sum().item())
            rew_cnt += len(rewards_list)
            adv_chunks: list[Any] = []
            for p_slot in range(len(meta)):
                grp = rew_t[p_slot * g_size : (p_slot + 1) * g_size]
                sd = float(grp.std(unbiased=False).item())
                if sd > 1e-4:
                    adv_chunks.append((grp - grp.mean()) / (sd + 1e-4))
                else:
                    adv_chunks.append(torch.zeros_like(grp))
            adv_t = torch.cat(adv_chunks, dim=0)
            rollout_chunks.append(
                (
                    gen_out.cpu(),
                    full_mask.cpu(),
                    comp_ids.cpu(),
                    comp_mask.cpu(),
                    adv_t.cpu(),
                    p_len,
                )
            )
            del p_ids, p_mask, gen_out, comp_ids, comp_mask, full_mask

    model.train()
    thinker.config.use_cache = False
    for gen_c, fmask_c, cids_c, cmask_c, adv_c, p_len in rollout_chunks:
        gen_d = gen_c.to(device, non_blocking=True)
        fmask_d = fmask_c.to(device, non_blocking=True)
        cids_d = cids_c.to(device, non_blocking=True)
        cmask_d = cmask_c.to(device, non_blocking=True)
        adv_d = adv_c.to(device, non_blocking=True)
        with torch.no_grad(), model.disable_adapter():
            ref_out = thinker(input_ids=gen_d, attention_mask=fmask_d, use_cache=False)
            ref_comp = ref_out.logits[:, p_len - 1 : -1, :].detach()
            del ref_out
        pol_out = thinker(input_ids=gen_d, attention_mask=fmask_d, use_cache=False)
        pol_comp = pol_out.logits[:, p_len - 1 : -1, :]
        l_grpo, kl_val = grpo_sequence_loss_and_kl(
            pol_comp, ref_comp, cids_d, cmask_d, adv_d, kl_beta=float(args.grpo_kl_beta)
        )
        loss = l_grpo / float(grad_accum)
        loss.backward()
        loss_total_val += float(loss.detach().item())
        kl_sum += float(kl_val.detach().item()) / float(grad_accum)
        del gen_d, fmask_d, cids_d, cmask_d, adv_d, ref_comp, pol_out, pol_comp, l_grpo, loss
    step_grpo_reward = round(rew_sum / max(1, rew_cnt), 4)
    step_grpo_kl = round(kl_sum, 5)

    return {
        "loss": loss_total_val,
        "grpo_mean_reward": step_grpo_reward,
        "grpo_kl": step_grpo_kl,
    }
