"""Full-optimizer-step WITNESS and CE+pool ablations, with exact replay."""

from __future__ import annotations
from witness import TwoPassWitnessStep
from witness.losses import conditional_answer_loss, standard_masked_ce_per_row, witness_pool_loss
from witness.margins import extract_step0_logits_and_targets, step0_margin
from .ablation_losses import pairwise_tifisher_loss
from recipes.text.data_collate import _collate_right_pad


def backward_pool_step(rows, *, model, pad_id, abstain_id, device, args):
    """Keep every positive and negative in one pool, including imbalanced additions."""
    micro_rows = 2 * args.micro_batch_pairs
    chunks = [rows[s : s + micro_rows] for s in range(0, len(rows), micro_rows)]
    pos_indices = [i for i, row in enumerate(rows) if not row[1]]
    neg_indices = [i for i, row in enumerate(rows) if row[1]]
    n_pos = len(pos_indices)
    hybrid = args.arm == "ce-witness"
    fisher = args.arm == "ti-fisher"
    scale = (0.5 if hybrid else 1.0) * args.lambda_disc

    def forward(chunk):
        ids, mask, labels = _collate_right_pad([row[0] for row in chunk], pad_id, device)
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        step0, _, _ = extract_step0_logits_and_targets(logits, labels)
        margins = step0_margin(step0, abstain_id)
        positive = [i for i, row in enumerate(chunk) if not row[1]]
        local = margins.sum() * 0.0
        if positive:
            local = (
                conditional_answer_loss(logits[positive], labels[positive], abstain_id).sum()
                / n_pos
            )
        if hybrid:
            ce = standard_masked_ce_per_row(logits, labels).sum() / len(rows)
            local = 0.5 * (local + ce)
        return margins, local

    def pool(margins):
        pos, neg = margins[pos_indices], margins[neg_indices]
        kwargs = {"margin": args.margin, "within_weight": args.within_weight}
        if fisher:
            loss = pairwise_tifisher_loss(pos, neg, lambda_var=args.lambda_var, **kwargs)[0]
        else:
            loss = witness_pool_loss(pos, neg, **kwargs)
        return scale * loss

    report = TwoPassWitnessStep().backward(chunks, forward=forward, pool_loss=pool)
    return {"loss": report.loss, "loss_ans": report.local_loss, "loss_disc": report.pool_loss}
