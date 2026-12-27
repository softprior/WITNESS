"""Exercise external text inputs and benchmark selection without model downloads."""

import json

import pytest

from data_tools import text_suite
from recipes.text import eval_runner
from recipes.text.train import parse_args


def _make_musique(root):
    path = root / "musique" / "musique_full_v1.0_dev.jsonl"
    path.parent.mkdir(parents=True)
    rows = [
        {
            "id": str(i),
            "question": "Where?",
            "answer": "Paris",
            "answerable": answerable,
            "paragraphs": [{"paragraph_text": "A long description of a city. " * 4}],
        }
        for i in range(4)
        for answerable in (True, False)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def test_external_rejects_unrecognized_or_partial_splits(tmp_path):
    suite = tmp_path / "suite"
    build = text_suite.build_external_evals
    with pytest.raises(FileNotFoundError, match="No supported"):
        build(tmp_path, suite)
    qasper = tmp_path / "qasper_raw"
    qasper.mkdir()
    (qasper / "qasper-dev-v0.3.json").write_text("{}")
    _make_musique(tmp_path)
    with pytest.raises(FileNotFoundError, match="both dev and test"):
        build(tmp_path, suite)
    assert not suite.exists()


def test_external_validates_sources_before_overwriting(tmp_path):
    path = _make_musique(tmp_path)
    suite = tmp_path / "suite"
    build = text_suite.build_external_evals
    manifest = build(tmp_path, suite)
    assert manifest["counts"]["eval_musique_full_total"] == 8
    assert manifest["counts"]["eval_musique_full_unanswerable"] == 4
    existing = suite / "eval_coqa_val.jsonl"
    existing.write_text("previous")
    with pytest.raises(FileExistsError, match="stale"):
        build(tmp_path, suite)
    assert existing.read_text() == "previous"
    path.write_text('{"answerable":"false"}\n')
    with pytest.raises(ValueError, match="boolean"):
        build(tmp_path, suite)


def test_external_checks_benchmark_names_and_integrity(tmp_path):
    _make_musique(tmp_path)
    suite = tmp_path / "suite"
    text_suite.build_external_evals(tmp_path, suite)
    select = eval_runner._select_benchmarks
    assert select(suite, "eval_musique_full") == ["eval_musique_full"]
    with pytest.raises(ValueError, match="Unknown"):
        select(suite, "eval_musique_typo")
    with pytest.raises(FileNotFoundError, match="eval_qasper_sci"):
        select(suite, "eval_musique_full,eval_qasper_sci")
    (suite / "eval_musique_full.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="does not match"):
        select(suite, "eval_musique_full")


def test_completed_directory_cannot_replace_fresh_evaluation(tmp_path):
    _make_musique(tmp_path)
    suite = tmp_path / "suite"
    text_suite.build_external_evals(tmp_path, suite)
    output = tmp_path / "eval"
    output.mkdir()
    marker = output / "EVAL-COMPLETE.json"
    marker.write_text('{"benchmarks":{"other":{}},"parity_diffs":{"other":1}}')
    args = parse_args(
        [
            "eval",
            "--suite-dir",
            str(suite),
            "--output-dir",
            str(output),
            "--device",
            "cpu",
            "--only-benchmarks",
            "eval_musique_full",
        ]
    )
    with pytest.raises(FileExistsError, match="fresh directory"):
        eval_runner.run_eval(args)

    assert marker.exists()
    assert not list(output.glob("*_predictions.jsonl"))


def test_coqa_and_qasper_together(tmp_path, monkeypatch):
    source = tmp_path / "coqa" / "data" / "validation-00000-of-00001.parquet"
    source.parent.mkdir(parents=True)
    source.touch()
    coqa_rows = [
        {
            "story": "The train leaves Paris.",
            "questions": ["Where does it leave?", "When?"],
            "answers": {"input_text": ["Paris", "unknown"]},
        }
    ]
    monkeypatch.setattr(text_suite, "_parquet_rows", lambda path: coqa_rows)
    qasper = tmp_path / "qasper_raw"
    qasper.mkdir()
    for split in ("dev", "test"):
        qa = {
            "question_id": split,
            "question": "Which method?",
            "answers": [{"answer": {"unanswerable": split == "test", "free_form_answer": "A"}}],
        }
        paper = {"abstract": "An abstract about method A. " * 5, "qas": [qa]}
        (qasper / f"qasper-{split}-v0.3.json").write_text(json.dumps({split: paper}))
    manifest = text_suite.build_external_evals(tmp_path, tmp_path / "suite")
    for name in ("eval_coqa_val", "eval_qasper_sci"):
        assert manifest["counts"][f"{name}_total"] == 2
        assert manifest["counts"][f"{name}_unanswerable"] == 1
