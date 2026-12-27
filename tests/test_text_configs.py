"""Validate the paired training and adapter-free evaluation presets."""

from pathlib import Path

import pytest

from recipes.text.train import parse_args

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize("path", sorted((CONFIGS / "text").glob("*.json")))
def test_main_schedule_and_seed_override(path):
    args = parse_args(["train", "--config", str(path), "--seed", "43"])
    assert args.seed == 43
    assert (args.epochs, args.max_steps, args.pairs_per_step) == (2, 200, 32)
    assert args.pairs_per_step % args.micro_batch_pairs == 0


def test_base_runs_without_an_adapter():
    path = CONFIGS / "evaluation" / "text.json"
    base = parse_args(["eval", "--config", str(path), "--adapter-dir", "", "--label", "Base"])
    assert base.adapter_dir == ""
    assert base.step0_batch_size == 1


@pytest.mark.parametrize("preset", ["lora_7b", "lora_olmo_7b"])
def test_main_methods_use_equal_training_budgets(preset):
    from recipes.text.schedule import build_schedule
    from recipes.text.train import TEXT_ARMS

    config = CONFIGS / "text" / f"{preset}.json"
    paired = None
    for arm in TEXT_ARMS:
        args = parse_args(["train", "--config", str(config), "--arm", arm])
        schedule = build_schedule(3200, args)
        assert args.seed == 42
        assert len(schedule) == 200
        if arm == "native-sft":
            assert all(len(batch) == 64 for batch in schedule)
            epoch = [view for batch in schedule[:100] for view in batch]
            assert sorted(epoch) == [(i, neg) for i in range(3200) for neg in (False, True)]
        else:
            assert all(len(batch) == 32 for batch in schedule)
            if paired is None:
                paired = schedule
            assert schedule == paired
        if arm == "grpo-abstain":
            assert args.grpo_group_size == 4
            assert args.grpo_kl_beta == 0.04
            assert args.grpo_wrong_penalty == 1
        if arm in {"row-dpo", "paired-dpo"}:
            assert args.dpo_beta == 0.1
