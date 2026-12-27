"""Check shared schedules, evidence diagnostics and AV exclusion semantics."""

import pytest

from recipes.evaluation.metrics import decomposition_vs_base
from recipes.learning_rate import cosine_lr
from witness_av_data.blocklist import (
    ContaminationError,
    audit_training_pool,
    build_witness_eval_blocklist,
    filter_clean_source_ids,
    load_blocklist,
    write_blocklist,
)


@pytest.mark.parametrize(
    "step,expected", [(0, 0.5), (1, 1.0), (2, 1.0), (6, 0.5), (10, 0.0), (11, 0.0)]
)
def test_cosine_warmup_and_decay_boundaries(step, expected):
    assert cosine_lr(step, warmup_steps=2, total_steps=10) == pytest.approx(expected)


def test_uniform_caution_changes_only_the_midpoint():
    shifts = decomposition_vs_base([0, 1], [2, 4], [-2, -1], [0, 2])
    assert shifts["mean_abs_delta_d"] == 0
    assert shifts["mean_delta_b"] == 2
    assert shifts["rho_diff_over_common"] == 0


def test_blocklist_handles_single_pass_inputs(tmp_path):
    digest = "f" * 64
    payload = build_witness_eval_blocklist(
        benchmarks_ids={"test": iter(["shared", "shared.wav"])},
        benchmarks_media_sha256={"test": iter([digest])},
    )
    frozen = load_blocklist(write_blocklist(payload, tmp_path / "blocklist.json"))
    assert frozen["benchmark_source_id_counts"] == {"test": 1}
    assert frozen["benchmark_media_sha256_counts"] == {"test": 1}
    clean, audit = filter_clean_source_ids(
        frozen, corpus_name="train", candidate_source_ids=iter(["clean", "shared.mp4", "clean"])
    )
    assert clean == ["clean"]
    assert audit["excluded_blocked_ids"] == 1
    assert audit["post_filter_verified_audit"]["passed"]
    with pytest.raises(ContaminationError):
        audit_training_pool(
            frozen, corpus_name="train", candidate_source_ids=clean, candidate_media_sha256=[digest]
        )
