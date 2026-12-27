"""Matched within-question and preference objectives."""

from __future__ import annotations
import torch
from witness.losses import (
    conditional_answer_loss,
    continuation_only_ce_per_row,
)
from witness.margins import extract_step0_logits_and_targets, step0_margin
from .ablation_losses import (
    within_pair_loss,
    row_dpo_step0_loss,
    paired_dpo_step0_loss,
)
from recipes.text.data_collate import _collate_right_pad


def backward_ablation_step(rows, *, model, lm, pad_id, abstain_id, device, args):
    micro_rows = 2 * args.micro_batch_pairs
    accum = len(rows) // micro_rows
    stats = {"loss": 0.0, "loss_ans": 0.0, "loss_disc": 0.0}
    for start in range(0, len(rows), micro_rows):
        chunk = rows[start : start + micro_rows]
        ids, mask, labels = _collate_right_pad([row[0] for row in chunk], pad_id, device)
        logits = lm(input_ids=ids, attention_mask=mask, use_cache=False).logits
        positive = [i for i, row in enumerate(chunk) if not row[1]]
        negative = [i for i, row in enumerate(chunk) if row[1]]
        step0, _, _ = extract_step0_logits_and_targets(logits, labels)
        margins = step0_margin(step0, abstain_id)
        if args.arm == "within-only":
            answer = conditional_answer_loss(logits[positive], labels[positive], abstain_id).mean()
            disc = within_pair_loss(margins[positive], margins[negative], margin=args.margin).mean()
            loss = (answer + args.lambda_disc * disc) / accum
            stats["loss_ans"] += float(answer.detach()) / accum
            stats["loss_disc"] += float(disc.detach()) / accum
        elif args.arm in {"row-dpo", "paired-dpo"}:
            with torch.no_grad(), model.disable_adapter():
                reference = lm(input_ids=ids, attention_mask=mask, use_cache=False).logits
                ref_step0, _, _ = extract_step0_logits_and_targets(reference, labels)
            if args.arm == "row-dpo":
                targets = [next(t for t in chunk[i][0][1] if t != -100) for i in positive]
                repeated = torch.tensor([t for t in targets for _ in range(2)], device=device)
                is_unans = torch.tensor([row[1] for row in chunk], device=device)
                disc = row_dpo_step0_loss(
                    step0,
                    ref_step0,
                    repeated,
                    abstain_id,
                    is_unanswerable=is_unans,
                    beta=args.dpo_beta,
                ).mean()
                answer = continuation_only_ce_per_row(logits[positive], labels[positive]).mean()
                loss = (disc + 0.5 * answer) / accum
            else:
                ref_m = step0_margin(ref_step0, abstain_id)
                disc = paired_dpo_step0_loss(
                    margins[positive],
                    margins[negative],
                    ref_m[positive],
                    ref_m[negative],
                    beta=args.dpo_beta,
                ).mean()
                answer = conditional_answer_loss(
                    logits[positive], labels[positive], abstain_id
                ).mean()
                loss = (answer + args.lambda_disc * disc) / accum
            stats["loss_ans"] += float(answer.detach()) / accum
            stats["loss_disc"] += float(disc.detach()) / accum
        else:
            raise ValueError(f"Unsupported supervised arm: {args.arm}")
        loss.backward()
        stats["loss"] += float(loss.detach())
    return stats
