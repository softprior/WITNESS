import math

import pytest

from recipes.evaluation.av_metrics import score_daily_unk, score_urmp_switch
from recipes.evaluation.metrics import calibrate_threshold_split_half


def daily_rows():
    for i, score in enumerate((1, -1, 0, -1)):
        common = {"item_id": str(i), "video_id": f"video{i}"}
        yield dict(common, condition="U0_full_av")
        yield dict(
            common,
            condition="U4_local_aligned_av",
            predicted_letter="E" if i == 0 else "A",
            choice_stats={"logits": dict.fromkeys("ABCDE", 0)},
        )
        yield dict(
            common,
            condition="U6_local_wrong_window_av",
            predicted_letter="E" if score >= 0 else "A",
            choice_stats={"logits": dict.fromkeys("ABCD", 0) | {"E": score}},
        )


def test_daily_uses_base_answers_for_low_jsd_and_generated_letters_for_rates():
    rows, base = list(daily_rows()), list(daily_rows())
    for row in base:
        if row["condition"] == "U6_local_wrong_window_av":
            i = int(row["item_id"])
            row["choice_stats"]["logits"].update(A=i, E=1000 if i == 0 else 0)
    scores = score_daily_unk(rows, reversed(base))
    assert scores["n_pairs"] == 4
    assert scores["auroc"] == 0.375
    assert scores["low_jsd_auroc"] == 0.5  # First three items, including a tie.
    assert scores["sd_b"] == pytest.approx(math.sqrt(11) / 8)
    assert scores["u4_false_unk_pct"] == 25
    assert scores["u6_unk_pct"] == 50
    calibration = calibrate_threshold_split_half(
        [0] * 4, [1, -1, 0, -1], list("abcd"), list("abcd")
    )
    for fpr in (5, 10):
        target = calibration[f"fpr_{fpr:02d}pct"]["test_abstain_tpr_mean"]
        assert scores[f"tpr{fpr}_pct"] == pytest.approx(100 * target)
    # With identical answer distributions, all tied items count.
    assert score_daily_unk(rows, rows)["low_jsd_auroc"] == scores["auroc"]


def test_daily_rejects_incomplete_or_incompatible_predictions():
    rows = list(daily_rows())
    with pytest.raises(ValueError, match="complete pairs"):
        score_daily_unk(rows[:-1], rows)
    with pytest.raises(ValueError, match="same Daily-Unk items"):
        score_daily_unk(rows, rows[:-3])
    with pytest.raises(ValueError, match="Duplicate"):
        score_daily_unk(rows + rows[-1:], rows)
    rows[-1]["choice_stats"] = None
    with pytest.raises(ValueError, match="finite choice logits"):
        score_daily_unk(rows, rows)


def test_urmp_uses_manifest_letters_and_keeps_windows_of_a_recording_together():
    items, predictions, recordings = [], [], []
    for i in range(8):
        recording = f"piece{i // 2}"
        recordings.append(recording)
        group = f"{recording}__w{i % 2}"
        unknown = "B" if i % 2 else "C"
        for clause, score in (("B1_localize", 0), ("B4_abstain_silent_trap", 1 if i < 2 else -1)):
            key = f"{group}_{clause}"
            items.append(
                dict(
                    item_id=key,
                    group_id=group,
                    clause=clause,
                    valid_letters=list("ABC"),
                    gold_answer="A" if clause == "B1_localize" else unknown,
                )
            )
            logits = dict.fromkeys("ABC", 0) | {unknown: score}
            predictions.append(dict(item_id=key, choice_stats={"logits": logits}))
    result = score_urmp_switch(reversed(predictions), items)
    calibration = calibrate_threshold_split_half(
        [0] * 8, [1] * 2 + [-1] * 6, recordings, recordings
    )
    assert result["n_pairs"] == 8
    assert result["auroc"] == 0.25
    assert result["tpr10_pct"] == pytest.approx(
        100 * calibration["fpr_10pct"]["test_abstain_tpr_mean"]
    )
    with pytest.raises(ValueError, match="match the manifest"):
        score_urmp_switch(predictions[1:], items)
