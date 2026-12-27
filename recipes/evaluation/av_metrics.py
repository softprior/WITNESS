"""Paired abstention metrics from AV predictions, with calibration by source."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from .metrics import calibrate_threshold_split_half, exact_auroc

Row = dict[str, Any]
_DAILY = ("U4_local_aligned_av", "U6_local_wrong_window_av")
_URMP = ("B1_localize", "B4_abstain_silent_trap")


def _logits(row: Row) -> dict[str, float]:
    values = (row.get("choice_stats") or {}).get("logits") or {}
    logits = {k: float(v) for k, v in values.items()}
    if len(logits) < 2 or not all(map(math.isfinite, logits.values())):
        raise ValueError(f"Expected finite choice logits for {row['item_id']}")
    return logits


def _margin(logits: dict[str, float], unknown: str) -> float:
    answers = [v for k, v in logits.items() if k != unknown]
    peak = max(answers)
    return logits[unknown] - (peak + math.log(sum(math.exp(v - peak) for v in answers)))


def _answer_jsd(first: Row, second: Row) -> float:
    """Compare the Base answer distributions conditional on not abstaining."""

    def distribution(row):
        logits = _logits(row)
        scores = np.array([logits[k] for k in "ABCD"], dtype=np.float64)
        weights = np.exp(scores - scores.max())
        return weights / weights.sum()

    p, q = distribution(first), distribution(second)
    mid = (p + q) / 2
    eps = 1e-12
    return 0.5 * sum(float(np.sum(x * np.log((x + eps) / (mid + eps)))) for x in (p, q))


def _pairs(rows: Iterable[Row], key: str, view: str, required: tuple[str, str]):
    grouped = {}
    for row in rows:
        name, label = str(row[key]), row[view]
        group = grouped.setdefault(name, {})
        if label in required:
            if label in group:
                raise ValueError(f"Duplicate {label} for {name}")
            group[label] = row
    if not grouped or any(len(group) != 2 for group in grouped.values()):
        raise ValueError(f"Expected complete pairs of {required}")
    left, right = required
    return {k: (grouped[k][left], grouped[k][right]) for k in sorted(grouped)}


def _scores(present, absent, groups):
    calibration = calibrate_threshold_split_half(present, absent, groups, groups)
    return {
        "n_pairs": len(present),
        "auroc": exact_auroc(present, absent),
        "tpr5_pct": 100 * calibration["fpr_05pct"]["test_abstain_tpr_mean"],
        "tpr10_pct": 100 * calibration["fpr_10pct"]["test_abstain_tpr_mean"],
    }


def score_daily_unk(records: Iterable[Row], base_records: Iterable[Row]) -> dict[str, float]:
    """Score U4 against U6. Reuse the same Base predictions for every model's Low-JSD slice."""
    pairs = _pairs(records, "item_id", "condition", _DAILY)
    base = (
        pairs if records is base_records else _pairs(base_records, "item_id", "condition", _DAILY)
    )
    if base.keys() != pairs.keys():
        raise ValueError("Base and model must cover the same Daily-Unk items")

    present, absent, videos, divergences = [], [], [], []
    false_unk = abstain = 0
    for item_id, (aligned, wrong) in pairs.items():
        video = str(aligned["video_id"])
        if any(str(row["video_id"]) != video for row in (wrong, *base[item_id])):
            raise ValueError(f"Mismatched videos for {item_id}")
        videos.append(video)
        for row, margins in ((aligned, present), (wrong, absent)):
            logits = _logits(row)
            if set(logits) != set("ABCDE"):
                raise ValueError("Daily-Unk requires the five options A through E")
            margins.append(_margin(logits, "E"))
        false_unk += aligned["predicted_letter"] == "E"
        abstain += wrong["predicted_letter"] == "E"
        divergences.append(_answer_jsd(*base[item_id]))

    # Use the upper middle value for even populations and keep all ties.
    threshold = sorted(divergences)[len(divergences) // 2]
    low = np.asarray(divergences) <= threshold
    pos, neg = np.asarray(present), np.asarray(absent)
    return {
        **_scores(pos, neg, videos),
        "low_jsd_auroc": exact_auroc(pos[low], neg[low]),
        "sd_b": float(np.std((pos + neg) / 2)),
        "u4_false_unk_pct": round(100 * false_unk / len(pairs), 2),
        "u6_unk_pct": round(100 * abstain / len(pairs), 2),
    }


def score_urmp_switch(records: Iterable[Row], items: Iterable[Row]) -> dict[str, float]:
    """Score B1 against B4 by window, holding out entire recordings for calibration."""
    predictions = {}
    for row in records:
        key = row["item_id"]
        if key in predictions:
            raise ValueError(f"Duplicate prediction for {key}")
        predictions[key] = row

    items = list(items)
    if len(items) != len(predictions) or {i["item_id"] for i in items} != predictions.keys():
        raise ValueError("URMP predictions must match the manifest items exactly")
    pairs = _pairs(items, "group_id", "clause", _URMP)
    present, absent, recordings = [], [], []
    for group, (played, silent) in pairs.items():
        unknown = silent["gold_answer"]
        for item, margins in ((played, present), (silent, absent)):
            logits = _logits(predictions[item["item_id"]])
            if unknown not in logits or set(logits) != set(item["valid_letters"]):
                raise ValueError(f"Invalid URMP options for {group}")
            margins.append(_margin(logits, unknown))
        recordings.append(group.split("__", 1)[0])
    scores = _scores(present, absent, recordings)
    return {key: scores[key] for key in ("n_pairs", "auroc", "tpr10_pct")}
