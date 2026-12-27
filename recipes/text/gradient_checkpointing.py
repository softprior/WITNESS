from __future__ import annotations

from typing import Any


def enable_verified_gradient_checkpointing(peft_model: Any) -> dict[str, int | bool]:
    """Put model into .train() mode and verify gradient checkpointing on every sub-tower.

    transformers.from_pretrained() leaves models in .eval() mode by default; without
    explicit .train() + per-subtower activation, GradientCheckpointingLayer.__call__
    can skip checkpointing and increase activation memory.
    """
    peft_model.train()
    unwrap = getattr(peft_model, "get_base_model", None)
    base = unwrap() if callable(unwrap) else peft_model
    thinker = getattr(base, "thinker", base)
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
    if n_layers == 0:
        raise RuntimeError("Cannot verify checkpointing: decoder layers were not found")
    if n_gc_layers != n_layers or n_train_layers != n_layers:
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
