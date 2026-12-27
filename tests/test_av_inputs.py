"""Processor contracts: exact conversation, modality flags, and causal label masking."""

import sys
from types import SimpleNamespace
import torch
import pytest
from recipes.av.data_collate import _build_train_inputs, AVItemDecodeDataset
from witness_av_data.benchmarks.daily_unknown import (
    build_daily_unknown_conversation,
    UNKNOWN_CONDITIONS,
)
from witness_av_data.benchmarks.dave import validate_dave_choices_and_gold
from witness_av_data.manifest import local_asset


class Processor:
    def __init__(self, full_length=7):
        self.calls = []
        self.conversations = []
        self.full_length = full_length

    def apply_chat_template(self, conversation, **kwargs):
        self.conversations.append((conversation, kwargs))
        return "full" if conversation[-1]["role"] == "assistant" else "prompt"

    def __call__(self, text, **kwargs):
        self.calls.append(kwargs)
        length = self.full_length if text == "full" else 4
        return {"input_ids": torch.arange(length)[None, :]}


def test_processor_masks_only_prompt_and_decodes_once(monkeypatch):
    decoded = []

    def process(conversation, **kwargs):
        decoded.append((conversation, kwargs))
        return ["audio"], None, ["video"]

    monkeypatch.setitem(sys.modules, "qwen_omni_utils", SimpleNamespace(process_mm_info=process))
    processor = Processor()
    inputs, labels = _build_train_inputs(
        processor, "clip.mp4", "clip.wav", "Question", "A", video_fps=1.5, video_max_pixels=2048
    )
    assert len(decoded) == 1
    assert decoded[0][1] == {"use_audio_in_video": False}
    content = decoded[0][0][1]["content"]
    assert content[0]["fps"] == 1.5
    assert content[0]["min_pixels"] == content[0]["max_pixels"] == 2048
    assert content[1] == {"type": "audio", "audio": "clip.wav"}
    assert all(call["use_audio_in_video"] is False for call in processor.calls)
    assert labels.tolist() == [[-100, -100, -100, -100, 4, 5, 6]]
    assert inputs["input_ids"].tolist() == [[0, 1, 2, 3, 4, 5, 6]]
    assert _build_train_inputs(Processor(4), "v", "a", "q", "a") is None
    assert _build_train_inputs(Processor(32769), "v", "a", "q", "a") is None


def test_decode_rejects_overlong_view(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "qwen_omni_utils",
        SimpleNamespace(process_mm_info=lambda *a, **kw: (None, None, None)),
    )
    row = dict(
        row_id="row-a",
        video="v",
        audio="a",
        question="q",
        answer="A",
        format_type="mcq5_with_E",
        video_fps=1.0,
        video_max_pixels=65536,
    )
    dataset = AVItemDecodeDataset(
        [{"kind": "global", "data": row}], inline_processor=Processor(32769)
    )
    with pytest.raises(RuntimeError):
        dataset[0]


def test_daily_unknown_preserves_conditions_and_local_window_prompt():
    item = dict(
        question="What?",
        choices=["A. a", "B. b", "C. c", "D. d"],
        video_path="full.mp4",
        audio_path="full.wav",
        c4_interval=[1.25, 4.75],
        c6_interval=[6.0, 9.5],
        clips={
            "c4": {"video": "local.mp4", "audio": "local.wav"},
            "c6": {"video": "wrong.mp4", "audio": "wrong.wav"},
        },
    )
    conversations = {
        condition: build_daily_unknown_conversation(item, condition)
        for condition in UNKNOWN_CONDITIONS
    }
    assert [part["type"] for part in conversations["U1_visual_only"][1]["content"]] == [
        "video",
        "text",
    ]
    assert [part["type"] for part in conversations["U2_audio_only"][1]["content"]] == [
        "audio",
        "text",
    ]
    assert "1.25s to 4.75s" in conversations["U4_local_aligned_av"][1]["content"][-1]["text"]
    assert conversations["U6_local_wrong_window_av"][1]["content"][0]["video"] == "wrong.mp4"


def test_dave_requires_published_none_of_above_and_ordinal():
    row = dict(
        type="regular",
        events=[{"narration": "door"}, {"narration": "door"}],
        overlayed_event_index=1,
        choice_metadata={
            "audio_visual_alignment": {
                "choices": [
                    "The first door",
                    "The second door",
                    "bell",
                    "rain",
                    "None of the above",
                ],
                "ground_truth": 1,
            }
        },
    )
    # Published ordinal syntax is checked independently of choice position.
    import witness_av_data.benchmarks.dave as dave

    ordinal = dave._DAVE_ORDINALS[1]
    row["choice_metadata"]["audio_visual_alignment"]["choices"][1] = f"{ordinal} time: door"
    choices, index = validate_dave_choices_and_gold(row)
    assert index == 1 and len(choices) == 5
    row["choice_metadata"]["audio_visual_alignment"]["ground_truth"] = 4
    with pytest.raises(ValueError):
        validate_dave_choices_and_gold(row)


def test_manifest_paths_cannot_escape(tmp_path):
    (tmp_path / "asset.wav").write_bytes(b"data")
    assert local_asset(tmp_path, "asset.wav") == tmp_path / "asset.wav"
    with pytest.raises(ValueError):
        local_asset(tmp_path, "../asset.wav")
    with pytest.raises(ValueError):
        local_asset(tmp_path, str(tmp_path / "asset.wav"))


@pytest.mark.parametrize("channel", ["", "invalid"])
def test_finevideo_rejects_missing_or_unknown_channel(tmp_path, channel):
    from witness_av_data.finevideo import build_finevideo_suite

    plan = {"items": [{"candidate_id": "sample", "channel": channel}]}
    with pytest.raises(ValueError, match="channel"):
        build_finevideo_suite([plan], set(), tmp_path / "quiet.wav", tmp_path)
