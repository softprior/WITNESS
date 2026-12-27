"""Explicit single-device orchestration shared by the matched training arms."""

from __future__ import annotations
import hashlib
import json
import time
from pathlib import Path
import torch
from recipes.text.model_loader import _get_lm, _load_thinker_and_tokenizer
from recipes.text.data_collate import _verify_batch_parity
from recipes.text.preparation import (
    read_jsonl,
    encode_training_pairs,
    step_rows,
)
from recipes.learning_rate import cosine_lr
from recipes.text.schedule import build_schedule
from recipes.text.optim import TrainingOptimizer
from recipes.text.pool_step import backward_pool_step
from recipes.text.ablations import backward_ablation_step
from recipes.text.ce import backward_ce_step
from recipes.text.grpo import backward_grpo_step
from recipes.text.utils import utc


def write_json(path, record):
    path.write_text(json.dumps(record, indent=2) + "\n")


def eos_token_ids(model, tokenizer):
    tokens = []
    if tokenizer.eos_token_id is not None:
        tokens.append(int(tokenizer.eos_token_id))
    configured = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    if isinstance(configured, int):
        configured = [configured]
    for token in configured or []:
        if int(token) not in tokens:
            tokens.append(int(token))
    return tokens


def train_step(batch, pairs, *, model, lm, tokenizer, abstain_id, device, args):
    if args.arm == "grpo-abstain":
        return backward_grpo_step(
            batch,
            pairs,
            model=model,
            thinker=lm,
            tok=tokenizer,
            device=device,
            args=args,
            eos_ids=eos_token_ids(lm, tokenizer),
        )
    rows = step_rows(batch, pairs, independent=args.arm == "native-sft")
    common = dict(model=lm, pad_id=tokenizer.pad_token_id, device=device)
    if args.arm in {"witness", "ti-fisher", "ce-witness"}:
        return backward_pool_step(rows, abstain_id=abstain_id, args=args, **common)
    if args.arm in {"native-sft", "syncce"}:
        return backward_ce_step(rows, micro_batch_pairs=args.micro_batch_pairs, **common)
    return backward_ablation_step(
        rows,
        model=model,
        lm=lm,
        pad_id=tokenizer.pad_token_id,
        abstain_id=abstain_id,
        device=device,
        args=args,
    )


def run_train(args) -> int:
    directory = Path(args.output_dir).resolve()
    if (directory / "COMPLETE.json").is_file() and not args.force:
        raise FileExistsError(
            f"Existing training run in {directory}. Use a fresh directory or --force."
        )
    directory.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    model, tokenizer, abstain_id = _load_thinker_and_tokenizer(
        Path(args.base_model),
        attach_fresh_lora=True,
        seed=args.seed,
        device=device,
    )
    lm = _get_lm(model)
    started = time.monotonic()
    raw_pairs = read_jsonl(args.train_pairs)
    pairs = encode_training_pairs(raw_pairs, tokenizer, abstain_id, grpo=args.arm == "grpo-abstain")
    schedule = build_schedule(len(pairs), args)
    parity_rows = [pair[key] for pair in pairs[:2] for key in ("pos", "neg")]
    parity = _verify_batch_parity(lm, parity_rows, tokenizer.pad_token_id, abstain_id, device)
    optimizer = TrainingOptimizer(model, lr=args.lr)
    trainable = sum(p.numel() for p in optimizer.trainable)
    mode = "lora_r32_a64"
    launch = {
        "schema": "witness_text_train_launch_v1",
        "arm": args.arm,
        "fine_tune_mode": mode,
        "n_trainable_params": trainable,
        "seed": args.seed,
        "base_model": Path(args.base_model).name,
        "n_train_pairs": len(pairs),
        "epochs": args.epochs,
        "pairs_per_step": args.pairs_per_step,
        "micro_batch_pairs": args.micro_batch_pairs,
        "total_steps": len(schedule),
        "lr": args.lr,
        "margin_gamma": args.margin,
        "within_weight": args.within_weight,
        "lambda_disc": args.lambda_disc,
        "lambda_var": args.lambda_var,
        "dpo_beta": args.dpo_beta,
        "unk_token_id": abstain_id,
        "tokenize_seconds": time.monotonic() - started,
        "batch_parity_max_diff": parity,
        "schedule_sha256": hashlib.sha256(
            json.dumps(schedule, sort_keys=True).encode()
        ).hexdigest(),
    }
    write_json(directory / "LAUNCH.json", launch)
    start_train = time.monotonic()
    for index, batch in enumerate(schedule):
        lr = args.lr * cosine_lr(index, max(1, round(len(schedule) * 0.05)), len(schedule))
        optimizer.zero_grad(lr)
        result = train_step(
            batch,
            pairs,
            model=model,
            lm=lm,
            tokenizer=tokenizer,
            abstain_id=abstain_id,
            device=device,
            args=args,
        )
        optimizer.step(result["loss"])
        if index == 0 or (index + 1) % 20 == 0 or index + 1 == len(schedule):
            print(f"[{args.arm}] {index + 1}/{len(schedule)} loss={result['loss']:.6f}", flush=True)
    checkpoint = directory / f"global_step_{len(schedule)}"
    del optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.save_pretrained(str(checkpoint))
    write_json(
        directory / "COMPLETE.json",
        {
            "schema": "witness_text_train_complete_v1",
            "completed_utc": utc(),
            "arm": args.arm,
            "fine_tune_mode": mode,
            "n_trainable_params": trainable,
            "lambda_disc": args.lambda_disc,
            "margin_gamma": args.margin,
            "within_weight": args.within_weight,
            "seed": args.seed,
            "total_steps": len(schedule),
            "train_wall_seconds": time.monotonic() - start_train,
            "final_loss": result["loss"],
            "adapter_dir": checkpoint.name,
        },
    )
    return 0
