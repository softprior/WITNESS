"""One-device AV LoRA training with exact paired schedules and scalar objectives."""

from __future__ import annotations
import argparse
import json
import math
import os
import random
import time
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from .data_collate import AVItemDecodeDataset, _identity_collate, _init_decode_worker_fn
from .model_loader import load_model, token_ids, save_checkpoint
from .model_helpers import split_lora_param_groups
from .objectives import StepContext, backward_step
from recipes.learning_rate import cosine_lr
from .schedule import _build_av_schedule

AV_ARMS = ("syncce", "witness")


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def run_train(args):
    destination = Path(args.output_dir)
    if (destination / "COMPLETE.json").is_file() and not args.force:
        raise FileExistsError(f"Existing run in {destination}. Use a fresh directory or --force.")
    if args.families_per_step < 1 or args.epochs < 1 or args.globals_per_step < 0:
        raise ValueError("Require positive epochs/families and nonnegative global anchors")
    families = read_jsonl(Path(args.suite_dir) / "finevideo_families.jsonl")
    globals_ = read_jsonl(Path(args.suite_dir) / "finevideo_globals.jsonl")
    if not families or (args.globals_per_step and not globals_):
        raise ValueError("The requested training schedule has an empty population")
    if len(families) < args.families_per_step:
        raise ValueError("Need at least families_per_step families to preserve fixed denominators")
    destination.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    os.environ.setdefault("FORCE_QWENVL_VIDEO_READER", "torchvision")
    model, processor = load_model(args.base_model, device=args.device, training=True)
    mcq_ids, unknown_id = token_ids(processor)
    steps, schedule_hash = _build_av_schedule(
        families,
        globals_,
        seed=args.seed,
        epochs=args.epochs,
        families_per_step=args.families_per_step,
        globals_per_step=args.globals_per_step,
    )
    dataset = AVItemDecodeDataset(
        [item for step in steps for item in step],
        inline_processor=processor if args.decode_workers == 0 else None,
    )
    loader_args = dict(
        batch_size=1,
        shuffle=False,
        num_workers=args.decode_workers,
        collate_fn=_identity_collate,
        pin_memory=True,
    )
    if args.decode_workers:
        if not Path(args.base_model).is_dir():
            raise ValueError("Decode workers require an already downloaded local model directory")
        loader_args.update(
            prefetch_factor=2,
            multiprocessing_context="spawn",
            worker_init_fn=partial(_init_decode_worker_fn, args.base_model),
        )
    loader = DataLoader(dataset, **loader_args)
    iterator = iter(loader)
    groups, thinker_params, encoder_params = split_lora_param_groups(
        model,
        thinker_lr=args.thinker_lr,
        encoder_lr=args.encoder_lr,
    )
    rates = [group["lr"] for group in groups]
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)
    context = StepContext(model, args.device, args, mcq_ids, unknown_id)
    total_steps = len(steps)
    warmup_steps = max(1, round(total_steps * 0.05))
    launch = {
        key: value
        for key, value in vars(args).items()
        if key not in {"base_model", "suite_dir", "output_dir", "device", "config"}
    }
    launch.update(total_steps=total_steps, schedule_sha256=schedule_hash)
    (destination / "LAUNCH.json").write_text(json.dumps(launch, indent=2) + "\n")
    started = time.monotonic()
    logs = []
    for index, spec in enumerate(steps):
        for group, rate in zip(optimizer.param_groups, rates, strict=True):
            group["lr"] = rate * cosine_lr(index, warmup_steps, total_steps)
        optimizer.zero_grad(set_to_none=True)
        record = backward_step(context, [next(iterator) for _ in spec])
        for name, params in (("thinker", thinker_params), ("encoder", encoder_params)):
            norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0)) if params else 0.0
            if not math.isfinite(norm):
                raise RuntimeError(f"Non-finite {name} gradient at step {index + 1}")
            record[f"grad_{name}"] = norm
        if not math.isfinite(record["loss"]):
            raise RuntimeError(f"Non-finite loss at step {index + 1}")
        optimizer.step()
        record["step"] = index + 1
        logs.append(record)
        print(json.dumps(record), flush=True)
    (destination / "train_steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in logs))
    export = save_checkpoint(model, args.base_model, destination / f"global_step_{total_steps}")
    complete = dict(
        arm=args.arm,
        seed=args.seed,
        total_steps=total_steps,
        train_wall_seconds=round(time.monotonic() - started, 2),
        final_loss=logs[-1]["loss"],
        export=export,
    )
    (destination / "COMPLETE.json").write_text(json.dumps(complete, indent=2) + "\n")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--arm", choices=AV_ARMS, default="witness")
    parser.add_argument("--suite-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--base-model", default="models/Qwen2.5-Omni-7B")
    parser.add_argument("--device", default="cuda:0")
    for name, default in (
        ("seed", 42),
        ("epochs", 4),
        ("families-per-step", 8),
        ("globals-per-step", 2),
        ("decode-workers", 0),
    ):
        parser.add_argument("--" + name, type=int, default=default)
    for name, default in (
        ("thinker-lr", 2e-5),
        ("encoder-lr", 5e-6),
        ("margin", 2.0),
        ("lambda-disc", 1.0),
        ("within-weight", 0.5),
    ):
        parser.add_argument("--" + name, type=float, default=default)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv=None):
    parser = build_parser()
    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.config:
        import yaml

        config = yaml.safe_load(preliminary.config.read_text())
        unknown = set(config) - {action.dest for action in parser._actions}
        if unknown:
            parser.error(f"Unknown configuration keys: {sorted(unknown)}")
        parser.set_defaults(**config)
    args = parser.parse_args(argv)
    if args.arm not in AV_ARMS:
        parser.error(f"Expected one of {AV_ARMS}, got {args.arm!r}")
    if not args.suite_dir or not args.output_dir:
        parser.error("--suite-dir and --output-dir are required")
    return run_train(args)


if __name__ == "__main__":
    raise SystemExit(main())
