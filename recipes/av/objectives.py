"""One optimizer step: exact AV denominators and format-stratified pools."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Any

import torch
from witness import TwoPassWitnessStep
from witness.margins import step0_margin, extract_step0_logits_and_targets
from witness.losses import (
    conditional_answer_loss,
    standard_masked_ce_per_row,
    continuation_only_ce_per_row,
    pool_loss_components,
)

PAIRS = (("local_positive", "displaced_window"), ("positive", "muted_audio_full_video"))


def _move_inputs(inputs, labels, device):
    moved = {
        key: value.to(
            device=device, dtype=torch.bfloat16 if value.is_floating_point() else value.dtype
        )
        if isinstance(value, torch.Tensor)
        else value
        for key, value in inputs.items()
    }
    return moved, labels.to(device)


@dataclass
class StepContext:
    model: Any
    device: Any
    args: Any
    mcq_ids: list[int]
    unknown_id: int

    @property
    def views(self):
        return 4 * self.args.families_per_step + self.args.globals_per_step

    @property
    def pairs(self):
        return 2 * self.args.families_per_step

    @property
    def answers(self):
        return 2 * self.args.families_per_step + self.args.globals_per_step

    def tokens(self, fmt):
        return (self.mcq_ids[-1], self.mcq_ids) if fmt == "mcq5_with_E" else (self.unknown_id, None)

    def run(self, prepared):
        inputs, labels = _move_inputs(*prepared, self.device)
        return self.model.thinker(**inputs, use_cache=False).logits, labels

    def margin(self, logits, labels, fmt):
        uid, candidates = self.tokens(fmt)
        step0, _, _ = extract_step0_logits_and_targets(logits, labels)
        return step0_margin(step0, uid, candidate_token_ids=candidates)

    def answer(self, logits, labels, fmt):
        uid, candidates = self.tokens(fmt)
        return conditional_answer_loss(logits, labels, uid, candidate_token_ids=candidates).mean()


def _pool_step(ctx, items):
    """Replay family views; global anchors run afterwards, preserving RNG order."""
    args = ctx.args
    rows, formats, globals_ = [], [], []
    for item in items:
        if item["kind"] == "global":
            globals_.append(item)
            continue
        for positive, negative in PAIRS:
            formats.append(item["format_type"])
            rows.extend(
                (
                    (item["views"][positive], item["format_type"], True),
                    (item["views"][negative], item["format_type"], False),
                )
            )

    def forward(row):
        prepared, fmt, positive = row
        logits, labels = ctx.run(prepared)
        margin = ctx.margin(logits, labels, fmt)
        if positive:
            local = ctx.answer(logits, labels, fmt) / ctx.answers
        else:
            local = 0.25 * continuation_only_ce_per_row(logits, labels).mean() / ctx.pairs
        return margin, local

    observed_margins = []

    def pool(margins):
        observed_margins.append(margins.detach())
        positives, negatives = margins[0::2], margins[1::2]
        total = margins.sum() * 0
        for fmt in ("mcq5_with_E", "open_ended"):
            indices = [i for i, kind in enumerate(formats) if kind == fmt]
            if not indices:
                continue
            loss, _, _ = pool_loss_components(
                positives[indices],
                negatives[indices],
                margin=args.margin,
                within_weight=args.within_weight,
            )
            total = total + args.lambda_disc * len(indices) / len(formats) * loss
        return total

    report = TwoPassWitnessStep().backward(rows, forward=forward, pool_loss=pool)
    local_value = float(report.local_loss)
    for item in globals_:
        logits, labels = ctx.run(item["prepared"])
        local = ctx.answer(logits, labels, item["format_type"]) / ctx.answers
        local.backward()
        local_value += float(local.detach())
    margins = observed_margins[0].reshape(-1, 4)
    return {
        "loss": local_value + float(report.pool_loss),
        "loss_ans": local_value,
        "loss_disc": float(report.pool_loss),
        "mean_dm_local": float((margins[:, 1] - margins[:, 0]).mean()),
        "mean_dm_muted": float((margins[:, 3] - margins[:, 2]).mean()),
    }


def _sync_ce_step(ctx, items):
    """Apply ordinary token CE to the same family views and global anchors."""
    total = 0.0
    deltas = [[], []]
    for item in items:
        if item["kind"] == "global":
            logits, labels = ctx.run(item["prepared"])
            loss = standard_masked_ce_per_row(logits, labels).mean() / ctx.views
            loss.backward()
            total += float(loss.detach())
            continue

        for pair_index, pair in enumerate(PAIRS):
            margins = []
            for name in pair:
                logits, labels = ctx.run(item["views"][name])
                margins.append(float(ctx.margin(logits, labels, item["format_type"]).detach()))
                loss = standard_masked_ce_per_row(logits, labels).mean() / ctx.views
                loss.backward()
                total += float(loss.detach())
            deltas[pair_index].append(margins[1] - margins[0])
    return {
        "loss": total,
        "loss_ans": 0.0,
        "loss_disc": 0.0,
        "mean_dm_local": sum(deltas[0]) / max(1, len(deltas[0])),
        "mean_dm_muted": sum(deltas[1]) / max(1, len(deltas[1])),
    }


def backward_step(ctx, items):
    """Accumulate a complete optimizer step without clipping or updating parameters."""
    if ctx.args.arm == "witness":
        return _pool_step(ctx, items)
    if ctx.args.arm == "syncce":
        return _sync_ce_step(ctx, items)
    raise ValueError(f"Unsupported audiovisual objective: {ctx.args.arm!r}")
