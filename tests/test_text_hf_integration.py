"""Offline integration with a randomly initialized tiny Hugging Face model.

This verifies execution and checkpoint formats; it is not a benchmark result.
"""

from __future__ import annotations
import json
import pytest
import torch

transformers = pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("tokenizers")
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.pre_tokenizers import ByteLevel
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
from recipes.text.train import main
from recipes.text.model_loader import _load_thinker_and_tokenizer
from recipes.text.generation import _score_and_generate_text_items


def make_local_model(directory):
    backend = Tokenizer(BPE(unk_token="<unk>"))
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    backend.decoder = ByteLevelDecoder()
    specials = ["<pad>", "<unk>", "<eos>", "Unknown", "<system>", "<user>", "<assistant>"]
    trainer = BpeTrainer(
        vocab_size=320, special_tokens=specials, initial_alphabet=ByteLevel.alphabet()
    )
    backend.train_from_iterator(
        [
            "You are a precise reading comprehension assistant. What color? blue is a color. no evidence."
        ],
        trainer,
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        unk_token="<unk>",
        eos_token="<eos>",
        additional_special_tokens=specials[3:],
    )
    tokenizer.chat_template = "{% for message in messages %}{{ '<' + message['role'] + '>' + message['content'] + '\\n' }}{% endfor %}{% if add_generation_prompt %}<assistant>{% else %}<eos>{% endif %}"
    tokenizer.save_pretrained(directory)
    torch.manual_seed(5)
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=512,
        tie_word_embeddings=True,
        pad_token_id=0,
        eos_token_id=2,
    )
    Qwen2ForCausalLM(config).save_pretrained(directory)


@pytest.mark.parametrize(
    "arm",
    [
        "native-sft",
        "grpo-abstain",
        "witness",
        "syncce",
        "within-only",
        "row-dpo",
        "paired-dpo",
        "ti-fisher",
        "ce-witness",
    ],
)
def test_native_train_save_reload_and_generate(tmp_path, arm):
    torch.set_num_threads(1)
    base = tmp_path / "model"
    make_local_model(base)
    suite = tmp_path / "suite"
    suite.mkdir()
    pairs = [
        dict(
            pair_id=f"p{i}",
            group_id=f"g{i}",
            source="fixture",
            context_pos="blue is a color.",
            context_neg="no evidence.",
            question="What color?",
            answer="blue",
            gold_answers=["blue"],
            abstain_text="Unknown",
        )
        for i in range(4)
    ]
    data = suite / "train_pairs.jsonl"
    data.write_text("".join(json.dumps(row) + "\n" for row in pairs))
    destination = tmp_path / "run"
    argv = [
        "train",
        "--base-model",
        str(base),
        "--train-pairs",
        str(data),
        "--output-dir",
        str(destination),
        "--device",
        "cpu",
        "--pairs-per-step",
        "2",
        "--micro-batch-pairs",
        "1",
        "--epochs",
        "1",
        "--grpo-max-new-tokens",
        "3",
        "--max-steps",
        "1",
    ]
    argv.extend(["--arm", arm])
    assert main(argv) == 0
    complete = json.loads((destination / "COMPLETE.json").read_text())
    steps = 2 if arm == "native-sft" else 1
    assert complete["total_steps"] == steps
    checkpoint = destination / f"global_step_{steps}"
    reloaded, tokenizer, abstain_id = _load_thinker_and_tokenizer(
        base, adapter_path=checkpoint, device=torch.device("cpu")
    )
    items = [
        dict(
            item_id="p0",
            pair_id=None,
            group_id="g0",
            source="fixture",
            context="blue is a color.",
            question="What color?",
            is_unanswerable=False,
            gold_answers=["blue"],
        )
    ]
    predictions, parity = _score_and_generate_text_items(
        reloaded,
        tokenizer,
        abstain_id,
        items,
        batch_size=1,
        max_new_tokens=2,
        device=torch.device("cpu"),
    )
    assert len(predictions) == 1 and parity == 0
    assert torch.isfinite(torch.tensor(predictions[0]["m_unk"]))
    assert isinstance(predictions[0]["raw_pred"], str)
    for name in ("eval_squad_removal", "eval_hotpot_removal"):
        (suite / f"{name}.jsonl").write_text(data.read_text())
    natural = [
        dict(
            item_id=f"{p['pair_id']}-{negative}",
            pair_id=None,
            group_id=p["group_id"],
            source="fixture",
            context=p["context_neg" if negative else "context_pos"],
            question=p["question"],
            is_unanswerable=negative,
            gold_answers=[] if negative else ["blue"],
        )
        for p in pairs
        for negative in (False, True)
    ]
    (suite / "eval_natural_squad2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in natural))
    target = tmp_path / "evaluation"
    assert (
        main(
            [
                "eval",
                "--base-model",
                str(base),
                "--adapter-dir",
                str(checkpoint),
                "--suite-dir",
                str(suite),
                "--output-dir",
                str(target),
                "--device",
                "cpu",
                "--max-new-tokens",
                "2",
                "--eval-batch-size",
                "2",
            ]
        )
        == 0
    )
    report = json.loads((target / "EVAL-COMPLETE.json").read_text())
    assert len(report["benchmarks"]) == 3
    assert all("calibrated_split_half" in item for item in report["benchmarks"].values())


def test_checkpoint_verification_unwraps_peft_decoder():
    from peft import LoraConfig, get_peft_model
    from recipes.text.gradient_checkpointing import enable_verified_gradient_checkpointing

    config = Qwen2Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = get_peft_model(
        Qwen2ForCausalLM(config),
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"),
    )
    report = enable_verified_gradient_checkpointing(model)
    assert report["decoder_layers_total"] == 2
    assert report["decoder_layers_gc"] == 2
    assert report["decoder_layers_training"] == 2
