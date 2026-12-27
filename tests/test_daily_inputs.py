import json

import pytest

from recipes.av.evaluate import evaluation_jobs, main, score
from witness_av_data.benchmarks.daily_unknown import UNKNOWN_CONDITIONS
from witness_av_data.manifest import sha256_file


@pytest.fixture
def item():
    return {
        "item_id": "question",
        "video_id": "source",
        "qa_type": "sound",
        "question": "Which instrument plays?",
        "choices": ["A. Cello", "B. Flute", "C. Violin", "D. Piano"],
        "gold_answer": "B",
        "video_path": "full.mp4",
        "audio_path": "full.wav",
        "c4_interval": [1, 2.5],
        "c6_interval": [3, 4.5],
        "clips": {
            "c4": {"video": "aligned.mp4", "audio": "aligned.wav"},
            "c6": {"video": "displaced.mp4", "audio": "displaced.wav"},
        },
    }


@pytest.mark.parametrize("preformatted", [False, True])
def test_daily_builds_all_five_views_and_scores_by_source(item, tmp_path, preformatted):
    if preformatted:
        item["choices"] = "\n".join(item["choices"])
    for stem in ("full", "aligned", "displaced"):
        for suffix in ("mp4", "wav"):
            (tmp_path / f"{stem}.{suffix}").write_bytes(b"media")
    jobs = evaluation_jobs("daily-unknown", [item], tmp_path)
    assert [row["condition"] for row, _ in jobs] == list(UNKNOWN_CONDITIONS)
    assert all(row["valid_letters"] == list("ABCDE") for row, _ in jobs)
    assert "E. Cannot be determined" in jobs[0][1][1]["content"][-1]["text"]
    assert "valid_letters" not in item
    records = [dict(row, predicted_letter="A") for row, _ in jobs]
    result = score("daily-unknown", [item], records, None)
    assert result["n_complete_items"] == result["n_unique_videos"] == 1
    assert result["by_qa_type"]["sound"]["U4_local_aligned_av"]["acc_gold_abcd_pct"] == 0


@pytest.mark.parametrize(
    "field,bad",
    [
        ("item_id", None),
        ("video_id", ""),
        ("qa_type", " "),
        ("question", 1),
        ("gold_answer", "E"),
        ("choices", ["A", "B", "C"]),
        ("choices", ["A", " ", "C", "D"]),
        ("choices", ["A. flute", "B. piano", "C. horn", "E. unknown"]),
        ("choices", ["A. flute", "B. piano", "C. horn", "D. "]),
        ("choices", "A. First B. Second C. Third E. Unknown"),
        ("video_path", None),
        ("audio_path", ""),
        ("c4_interval", [0]),
        ("c4_interval", [False, 2]),
        ("c4_interval", [0, float("inf")]),
        ("c6_interval", [-1, 2]),
        ("c6_interval", [1, 1]),
        ("c6_interval", [1, 2.5]),
        ("clips", {"c4": {"video": "clip.mp4"}}),
    ],
)
def test_invalid_daily_item_fails_before_media_loading(item, tmp_path, field, bad):
    item[field] = bad
    with pytest.raises(ValueError, match=field):
        evaluation_jobs("daily-unknown", [item], tmp_path)


def test_input_audit_rejects_missing_source_id(item, tmp_path):
    del item["video_id"]
    manifest = tmp_path / "questions.json"
    manifest.write_text(json.dumps({"items": [item]}))
    output = tmp_path / "audit"
    with pytest.raises(ValueError, match="video_id"):
        main(
            [
                "--benchmark",
                "daily-unknown",
                "--manifest",
                str(manifest),
                "--manifest-sha256",
                sha256_file(manifest),
                "--media-root",
                str(tmp_path),
                "--output-dir",
                str(output),
                "--audit-inputs",
            ]
        )
    assert not output.exists()


@pytest.mark.parametrize("name", ["RESULTS.json", "predictions.jsonl"])
def test_existing_av_run_is_never_reused(tmp_path, name):
    previous = tmp_path / name
    previous.write_text("unreadable")
    with pytest.raises(FileExistsError, match="fresh directory"):
        main(
            [
                "--benchmark",
                "daily-unknown",
                "--manifest",
                "input.json",
                "--manifest-sha256",
                "0" * 64,
                "--media-root",
                str(tmp_path),
                "--output-dir",
                str(tmp_path),
            ]
        )
    assert previous.read_text() == "unreadable"
