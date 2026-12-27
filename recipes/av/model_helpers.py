from __future__ import annotations
from typing import Any

LORA_TARGET_REGEX = (
    r"(?:thinker\.model\.layers\.\d+\.(?:self_attn\.[qkvo]_proj|mlp\.(?:gate|up|down)_proj)|"
    r"thinker\.visual\.(?:blocks\.\d+\.(?:attn\.(?:qkv|proj)|mlp\.(?:gate|up|down)_proj)|"
    r"merger\.mlp\.(?:0|2))|"
    r"thinker\.audio_tower\.(?:layers\.\d+\.(?:self_attn\.(?:q|k|v|out)_proj|fc[12])|proj[12]?))"
)

MODALITY_TOWER_PREFIXES = (
    "thinker.visual.",
    "thinker.audio_tower.",
)

PROCESSOR_ASSET_FILES = (
    "preprocessor_config.json",
    "processor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.json",
    "chat_template.jinja",
    "special_tokens_map.json",
    "added_tokens.json",
)


def enable_verified_gradient_checkpointing(peft_model: Any) -> dict[str, int | bool]:
    """Put model into .train() mode and verify gradient checkpointing on every sub-tower.

    transformers.from_pretrained() leaves models in .eval() mode by default; without
    explicit .train() + per-subtower activation, GradientCheckpointingLayer.__call__
    silently bypasses checkpointing and blows up VRAM on long AV sequences.
    """
    peft_model.train()
    thinker = getattr(peft_model, "thinker", peft_model)
    thinker.train()
    if hasattr(thinker, "config"):
        thinker.config.use_cache = False

    gc_kwargs = {"use_reentrant": False}
    for sub_name in (None, "model", "visual", "audio_tower"):
        sub = thinker if sub_name is None else getattr(thinker, sub_name, None)
        if sub is None:
            continue
        sub.train()
        if hasattr(sub, "gradient_checkpointing_enable"):
            try:
                sub.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gc_kwargs)
            except (ValueError, TypeError, NotImplementedError):
                pass
        if hasattr(sub, "enable_input_require_grads"):
            try:
                sub.enable_input_require_grads()
            except Exception:
                pass

    # Verify decoder layers actually have gradient_checkpointing=True and training=True
    text_model = getattr(thinker, "model", None)
    layers = getattr(text_model, "layers", None) if text_model is not None else None
    n_layers = len(layers) if layers is not None else 0
    n_gc_layers = (
        sum(1 for lyr in layers if bool(getattr(lyr, "gradient_checkpointing", False)))
        if layers is not None
        else 0
    )
    n_train_layers = (
        sum(1 for lyr in layers if bool(getattr(lyr, "training", False)))
        if layers is not None
        else 0
    )
    if n_layers > 0 and (n_gc_layers != n_layers or n_train_layers != n_layers):
        raise RuntimeError(
            f"Gradient checkpointing verification FAILED: layers={n_layers}, "
            f"gc_enabled={n_gc_layers}, training={n_train_layers}"
        )

    visual = getattr(thinker, "visual", None)
    audio = getattr(thinker, "audio_tower", None)
    return {
        "decoder_layers_total": n_layers,
        "decoder_layers_gc": n_gc_layers,
        "decoder_layers_training": n_train_layers,
        "visual_gc": bool(getattr(visual, "gradient_checkpointing", False)) if visual else False,
        "audio_gc": bool(getattr(audio, "gradient_checkpointing", False)) if audio else False,
    }


def split_lora_param_groups(
    model: Any, *, thinker_lr: float, encoder_lr: float
) -> tuple[list[dict[str, Any]], list[Any], list[Any]]:
    """Separate Thinker LoRA vs Vision/Audio tower LoRA for 4:1 LR & separate grad clip."""
    thinker_params: list[Any] = []
    encoder_params: list[Any] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        norm_name = name.replace("base_model.model.", "").replace("module.", "")
        if any(norm_name.startswith(pref) for pref in MODALITY_TOWER_PREFIXES):
            encoder_params.append(p)
        else:
            thinker_params.append(p)
    groups: list[dict[str, Any]] = []
    if thinker_params:
        groups.append({"params": thinker_params, "lr": thinker_lr, "weight_decay": 0.0})
    if encoder_params:
        groups.append({"params": encoder_params, "lr": encoder_lr, "weight_decay": 0.0})
    if not groups:
        raise RuntimeError("Zero trainable LoRA parameters found")
    return groups, thinker_params, encoder_params
