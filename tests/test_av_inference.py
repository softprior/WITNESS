"""Verify greedy generation kwargs, choice logits, failure denominators, and export assets."""

from types import SimpleNamespace
import torch
import pytest
from torch import nn

from recipes.av.inference import _run_batched_mcq
from recipes.av.model_loader import save_checkpoint, load_model


class Processor:
    def __init__(self, length=3):
        self.tokenizer = SimpleNamespace(padding_side="right")
        self.length = length

    def apply_chat_template(self, *args, **kwargs):
        return "prompt"

    def __call__(self, **kwargs):
        assert self.tokenizer.padding_side == "left"
        assert kwargs["use_audio_in_video"] is False
        return {
            "input_ids": torch.ones((1, self.length), dtype=torch.long),
            "attention_mask": torch.ones((1, self.length), dtype=torch.long),
        }

    def batch_decode(self, tokens, **kwargs):
        return ["A"]


class GenerationModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.thinker = nn.Module()
        self.thinker.lm_head = nn.Linear(8, 8, bias=False)
        self.kwargs = None
        self.eval()

    @property
    def dtype(self):
        return torch.float32

    def generate(self, input_ids, **kwargs):
        self.kwargs = kwargs
        self.thinker.lm_head(torch.ones((1, input_ids.shape[1], 8)))
        return torch.cat((input_ids, torch.tensor([[1, 7]])), dim=1)


def payload():
    item = dict(
        item_id="a",
        video_id="v",
        gold_answer="A",
        valid_letters=list("AB"),
        question_type_id="audio",
    )
    return [(item, [], None, None, None)]


def test_greedy_selected_logits_and_metadata():
    model, processor = GenerationModel(), Processor()
    predictor = SimpleNamespace(model=model, thinker=model.thinker, processor=processor)
    result = _run_batched_mcq(predictor, "cpu", {"A": 1, "B": 2}, 7, {7}, payload())[0]
    assert model.kwargs["return_audio"] is False
    assert model.kwargs["thinker_do_sample"] is False
    assert model.kwargs["thinker_max_new_tokens"] == 10
    assert result["predicted_letter"] == "A" and result["correct"]
    assert result["question_type_id"] == "audio"
    assert result["ended_eos"]
    assert set(result["choice_stats"]["probs"]) == {"A", "B"}
    assert processor.tokenizer.padding_side == "right"
    assert not model.thinker.lm_head._forward_hooks
    assert not model.thinker.lm_head._forward_pre_hooks


def test_context_refusal_does_not_call_model():
    model, processor = GenerationModel(), Processor(32760)
    predictor = SimpleNamespace(model=model, thinker=model.thinker, processor=processor)
    result = _run_batched_mcq(predictor, "cpu", {"A": 1, "B": 2}, 7, {7}, payload())[0]
    assert model.kwargs is None
    assert result["status"] == "context_exceeded_refused"
    assert result["correct"] is False


def test_export_preserves_processor_asset_bytes(tmp_path):
    source = tmp_path / "model"
    destination = tmp_path / "adapter"
    source.mkdir()
    content = b'{"unchanged": true}\n'
    (source / "tokenizer_config.json").write_bytes(content)

    class Adapter:
        def save_pretrained(self, path):
            (path / "adapter_config.json").write_text("{}")

    result = save_checkpoint(Adapter(), source, destination)
    assert (destination / "tokenizer_config.json").read_bytes() == content
    assert result["processor_assets_copied"] == ["tokenizer_config.json"]
    assert not list(destination.glob("*.tmp"))


def test_model_execution_has_explicit_cpu_boundary():
    with pytest.raises(RuntimeError, match="requires CUDA"):
        load_model("model-directory", device="cpu")
