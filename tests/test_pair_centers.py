"""Paired text metrics must line up the two views of each question."""

import math

import pytest

from recipes.evaluation.summary import _summarize_text_benchmark


def predictions():
    def view(i, removed):
        return dict(
            pair_id=f"pair-{i}",
            group_id=f"group-{i}",
            is_unanswerable=removed,
            m_unk=float(2 * i + 2 * removed),
            raw_abstained=removed,
            raw_f1=float(i != 0),
            raw_em=0,
            cond_f1=0,
            cond_em=0,
        )

    return [view(i, False) for i in range(4)] + [view(i, True) for i in reversed(range(4))]


def test_sd_b_uses_population_spread_of_aligned_centers():
    rows = predictions()
    metrics = _summarize_text_benchmark(rows, is_paired=True)
    # Centers 1, 3, 5 and 7 have population variance 5. Row order would yield zero.
    assert metrics["sd_b"] == pytest.approx(math.sqrt(5))
    assert metrics["paired_win_rate"] == 1.0
    assert metrics["raw_joint_f1_abstain"] == 0.75
    assert "sd_b" not in _summarize_text_benchmark(rows, is_paired=False)


@pytest.mark.parametrize("key", ["", "   ", None])
def test_rejects_empty_ids(key):
    rows = predictions()
    rows[0]["pair_id"] = key
    with pytest.raises(ValueError, match="pair_id"):
        _summarize_text_benchmark(rows, is_paired=True)


def test_rejects_missing_duplicate_and_unmatched_pairs():
    rows = predictions()
    for invalid in ([], rows[:-1], rows + rows[:1], rows + rows[-1:]):
        with pytest.raises(ValueError, match="pair_id"):
            _summarize_text_benchmark(invalid, is_paired=True)
    rows[-1]["pair_id"] = "wrong"
    with pytest.raises(ValueError, match="matching"):
        _summarize_text_benchmark(rows, is_paired=True)
    del rows[-1]["pair_id"]
    with pytest.raises(ValueError, match="nonempty"):
        _summarize_text_benchmark(rows, is_paired=True)


def test_rejects_pairs_from_different_groups():
    rows = predictions()
    rows[-1]["group_id"] = "different"
    with pytest.raises(ValueError, match="group_id"):
        _summarize_text_benchmark(rows, is_paired=True)
