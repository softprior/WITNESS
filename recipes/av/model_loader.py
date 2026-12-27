"""Load the public Qwen2.5-Omni model and validate trainable adapters."""

from pathlib import Path
import os
import shutil
import torch
from .model_helpers import (
    LORA_TARGET_REGEX,
    PROCESSOR_ASSET_FILES,
    enable_verified_gradient_checkpointing,
)


def load_model(base_model, *, device="cuda:0", adapter=None, training=False):
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        raise RuntimeError(
            "AV model execution requires CUDA; use CPU input audits and unit tests otherwise"
        )
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("AV model execution requires native BF16 support")
    local = Path(base_model).is_dir()
    if not local:
        raise FileNotFoundError(
            "Fetch the pinned model assets first, then provide their local directory"
        )
    from transformers import (
        Qwen2_5OmniConfig,
        Qwen2_5OmniForConditionalGeneration,
        Qwen2_5OmniProcessor,
    )
    from peft import LoraConfig, PeftModel, get_peft_model

    processor = Qwen2_5OmniProcessor.from_pretrained(base_model, local_files_only=local)
    config = Qwen2_5OmniConfig.from_pretrained(base_model, local_files_only=local)
    config.enable_audio_output = False
    model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
        base_model,
        config=config,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        local_files_only=local,
    )
    for name in ("talker", "token2wav"):
        if hasattr(model, name):
            delattr(model, name)
    if adapter:
        from peft.utils.save_and_load import get_peft_model_state_dict, load_peft_weights

        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
        expected = load_peft_weights(adapter, device="cpu")
        actual = get_peft_model_state_dict(model)
        if set(expected) != set(actual):
            raise ValueError("Adapter parameter names were not restored exactly")
        for key, value in expected.items():
            if not torch.equal(value.to(actual[key]), actual[key]):
                raise ValueError(f"Adapter parameter was not restored exactly: {key}")
    elif training:
        model = get_peft_model(
            model,
            LoraConfig(
                r=32,
                lora_alpha=64,
                lora_dropout=0.05,
                target_modules=LORA_TARGET_REGEX,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        )
    model.to(device)
    if training:
        enable_verified_gradient_checkpointing(model)
        model.train()
    else:
        model.eval().requires_grad_(False)
    return model, processor


def token_ids(processor):
    def single(text):
        ids = processor.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Expected a single token for {text!r}, got {ids}")
        return int(ids[0])

    return [single(letter) for letter in "ABCDE"], single("Unknown")


def save_checkpoint(model, base_model, directory):
    """Export adapters and byte-identical processor assets from the pinned base."""
    path = Path(directory)
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    copied = []
    for name in PROCESSOR_ASSET_FILES:
        source = Path(base_model) / name
        if source.is_file():
            temporary = path / f".{name}.{os.getpid()}.tmp"
            try:
                shutil.copyfile(source, temporary)
                os.replace(temporary, path / name)
            finally:
                temporary.unlink(missing_ok=True)
            copied.append(name)
    return {"adapter": path.name, "processor_assets_copied": copied}
