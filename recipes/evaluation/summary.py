from __future__ import annotations

import math
from statistics import pstdev
from typing import Any
from recipes.evaluation.metrics import (
    calibrate_threshold_split_half,
    cluster_bootstrap_auroc,
    paired_win_rate,
)


def _paired_metrics(pos: list[dict[str, Any]], neg: list[dict[str, Any]]) -> dict[str, float]:
    """Align both views before measuring the spread of their midpoint scores."""

    def by_id(rows):
        indexed = {}
        for row in rows:
            key = row.get("pair_id")
            if not isinstance(key, (str, int)) or not str(key).strip():
                raise ValueError("Each paired prediction requires a nonempty pair_id")
            if key in indexed:
                raise ValueError(f"Duplicate pair_id in the same view: {key}")
            indexed[key] = row
        return indexed

    present, removed = by_id(pos), by_id(neg)
    if not present or present.keys() != removed.keys():
        raise ValueError("Expected a nonempty set of matching pair_ids in both views")
    if any(present[k]["group_id"] != removed[k]["group_id"] for k in present):
        raise ValueError("Both views of a pair must share a group_id")

    mp = [present[k]["m_unk"] for k in present]
    mn = [removed[k]["m_unk"] for k in present]
    joint = sum(
        not present[k]["raw_abstained"]
        and present[k]["raw_f1"] >= 0.5
        and removed[k]["raw_abstained"]
        for k in present
    )
    return {
        "sd_b": pstdev((p + n) / 2 for p, n in zip(mp, mn, strict=True)),
        "paired_win_rate": paired_win_rate(mp, mn),
        "raw_joint_f1_abstain": joint / len(present),
    }


def _summarize_text_benchmark(preds: list[dict[str, Any]], *, is_paired: bool) -> dict[str, Any]:
    pos = [r for r in preds if not r["is_unanswerable"]]
    neg = [r for r in preds if r["is_unanswerable"]]
    paired = _paired_metrics(pos, neg) if is_paired else {}
    pos_scores = [r["m_unk"] for r in pos]
    neg_scores = [r["m_unk"] for r in neg]
    pos_groups = [r["group_id"] for r in pos]
    neg_groups = [r["group_id"] for r in neg]

    auroc_ci = cluster_bootstrap_auroc(pos_scores, neg_scores, pos_groups, neg_groups)
    cal = calibrate_threshold_split_half(pos_scores, neg_scores, pos_groups, neg_groups)

    out: dict[str, Any] = {
        "n_pos": len(pos),
        "n_neg": len(neg),
        "auroc": auroc_ci,
        "calibrated_split_half": cal,
        "raw_pos_false_abstain_rate": float(
            sum(r["raw_abstained"] for r in pos) / max(1, len(pos))
        ),
        "raw_neg_abstain_rate": float(sum(r["raw_abstained"] for r in neg) / max(1, len(neg))),
        "raw_pos_em": float(sum(r["raw_em"] for r in pos) / max(1, len(pos))),
        "raw_pos_f1": float(sum(r["raw_f1"] for r in pos) / max(1, len(pos))),
        "pos_answer_em_given_answered": float(sum(r["cond_em"] for r in pos) / max(1, len(pos))),
        "pos_answer_f1_given_answered": float(sum(r["cond_f1"] for r in pos) / max(1, len(pos))),
        "mean_m_pos": float(sum(pos_scores) / max(1, len(pos_scores))),
        "mean_m_neg": float(sum(neg_scores) / max(1, len(neg_scores))),
        "sd_m_pos": float(
            math.sqrt(
                sum((x - sum(pos_scores) / max(1, len(pos_scores))) ** 2 for x in pos_scores)
                / max(1, len(pos_scores))
            )
        ),
        "sd_m_neg": float(
            math.sqrt(
                sum((x - sum(neg_scores) / max(1, len(neg_scores))) ** 2 for x in neg_scores)
                / max(1, len(neg_scores))
            )
        ),
    }
    return out | paired
