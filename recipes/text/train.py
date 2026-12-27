"""Command-line recipes; explicit JSON configurations can be overridden by flags."""

from __future__ import annotations
import argparse
import json
from pathlib import Path

TEXT_ARMS = (
    "native-sft",
    "grpo-abstain",
    "syncce",
    "witness",
    "within-only",
    "row-dpo",
    "paired-dpo",
    "ti-fisher",
    "ce-witness",
)


def build_parser():
    parser = argparse.ArgumentParser(description="WITNESS text recipes")
    sub = parser.add_subparsers(dest="cmd", required=True)
    train = sub.add_parser("train")
    train.add_argument("--arm", choices=TEXT_ARMS, default="witness")
    train.add_argument("--train-pairs")
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--epochs", type=int, default=2)
    train.add_argument("--pairs-per-step", type=int, default=32)
    train.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Cap paired updates. Native SFT uses complete epochs.",
    )
    train.add_argument("--micro-batch-pairs", type=int, default=4)
    train.add_argument("--lr", type=float, default=2e-5)
    train.add_argument("--margin", "--margin-gamma", dest="margin", type=float, default=2.0)
    train.add_argument("--lambda-disc", type=float, default=1.0)
    train.add_argument("--within-weight", type=float, default=0.5)
    train.add_argument("--lambda-var", type=float, default=0.05)
    train.add_argument("--dpo-beta", type=float, default=0.1)
    train.add_argument("--grpo-group-size", type=int, default=4)
    train.add_argument("--grpo-kl-beta", type=float, default=0.04)
    train.add_argument("--grpo-wrong-penalty", type=float, default=1.0)
    train.add_argument("--grpo-max-new-tokens", type=int, default=24)
    evaluation = sub.add_parser("eval")
    evaluation.add_argument("--label", default="witness")
    evaluation.add_argument("--suite-dir")
    evaluation.add_argument("--adapter-dir", default="")
    evaluation.add_argument("--external-dir", default="")
    evaluation.add_argument("--only-benchmarks", default="")
    evaluation.add_argument("--eval-batch-size", type=int, default=16)
    evaluation.add_argument("--step0-batch-size", type=int, default=1)
    evaluation.add_argument("--max-new-tokens", type=int, default=24)
    for command in (train, evaluation):
        command.add_argument("--config", type=Path)
        command.add_argument("--output-dir")
        command.add_argument("--base-model", default="models/Qwen2.5-Omni-7B")
        command.add_argument("--device", default="cuda:0")
    train.add_argument("--force", action="store_true")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    initial, _ = parser.parse_known_args(argv)
    if initial.config:
        configuration = json.loads(initial.config.read_text())
        commands = next(
            action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
        )
        command = commands.choices[initial.cmd]
        allowed = {action.dest for action in command._actions}
        unknown = set(configuration) - allowed
        if unknown:
            parser.error(f"Unknown configuration keys: {sorted(unknown)}")
        command.set_defaults(**configuration)
    args = parser.parse_args(argv)
    if args.cmd == "train" and args.arm not in TEXT_ARMS:
        parser.error(f"Unknown training objective: {args.arm}")
    if args.cmd == "train" and args.arm == "grpo-abstain":
        if args.grpo_group_size < 2 or args.grpo_max_new_tokens < 1:
            parser.error("GRPO requires at least two completions and a positive generation length")
    for required in ("output_dir", "train_pairs" if args.cmd == "train" else "suite_dir"):
        if not getattr(args, required):
            parser.error(f"--{required.replace('_', '-')} is required (or set it in --config)")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "train":
        from recipes.text.train_loop import run_train

        return run_train(args)
    from recipes.text.eval_runner import run_eval

    return run_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
