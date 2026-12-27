from __future__ import annotations

import random
from pathlib import Path
from typing import Any
from data_tools.prompts import TEXT_ABSTAIN_TEXT
from recipes.text.gradient_checkpointing import enable_verified_gradient_checkpointing

TEXT_LORA_REGEX = (
    r"thinker\.model\.layers\.\d+\.(?:self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)"
)

CAUSAL_LM_LORA_REGEX = r"model\.layers\.\d+\.(?:self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)"


def _get_lm(model: Any) -> Any:
    """Return the causal LM module for either Qwen2.5-Omni (model.thinker) or standalone CausalLM."""
    return getattr(model, "thinker", model)


def _load_thinker_and_tokenizer(
    base_model: Path,
    *,
    adapter_path: Path | None = None,
    attach_fresh_lora: bool = False,
    seed: int = 42,
    device: Any,
) -> tuple[Any, Any, int]:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoTokenizer,
        Qwen2_5OmniConfig,
        Qwen2_5OmniForConditionalGeneration,
    )

    tok = AutoTokenizer.from_pretrained(str(base_model), local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    unk_ids = tok.encode(TEXT_ABSTAIN_TEXT, add_special_tokens=False)
    if len(unk_ids) != 1:
        raise RuntimeError(f"Expected single token for {TEXT_ABSTAIN_TEXT!r}, got {unk_ids}")
    unk_token_id = int(unk_ids[0])

    torch.manual_seed(seed)
    random.seed(seed)
    raw_cfg = AutoConfig.from_pretrained(str(base_model), local_files_only=True)
    is_omni = getattr(raw_cfg, "model_type", "") == "qwen2_5_omni"
    if is_omni:
        cfg = Qwen2_5OmniConfig.from_pretrained(str(base_model), local_files_only=True)
        cfg.enable_audio_output = False
        model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            str(base_model),
            config=cfg,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="flash_attention_2" if device.type == "cuda" else "sdpa",
            local_files_only=True,
        )
        for key in ("talker", "token2wav"):
            if getattr(model, key, None) is not None:
                setattr(model, key, None)
        lora_regex = TEXT_LORA_REGEX
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(base_model),
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            attn_implementation="flash_attention_2" if device.type == "cuda" else "sdpa",
            local_files_only=True,
        )
        lora_regex = CAUSAL_LM_LORA_REGEX

    if adapter_path is not None:
        model = PeftModel.from_pretrained(
            model, str(adapter_path), is_trainable=False, local_files_only=True
        ).to(device)
        model.eval()
    elif attach_fresh_lora:
        model = get_peft_model(
            model,
            LoraConfig(
                r=32,
                lora_alpha=64,
                lora_dropout=0.05,
                target_modules=lora_regex,
                bias="none",
                task_type="CAUSAL_LM",
            ),
        ).to(device)
        model.train()
        enable_verified_gradient_checkpointing(model)
    else:
        model = model.to(device)
        model.eval()
    return model, tok, unk_token_id
