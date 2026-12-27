"""Check evaluation grouping and GRPO rewards."""

from recipes.evaluation.metrics import (
    exact_auroc,
    calibrate_threshold_split_half,
    cluster_bootstrap_auroc,
)
from recipes.text.grpo_loss import compute_completion_mask, compute_grpo_abstention_reward
import torch


def test_metrics_ties_orientation_and_determinism():
    assert exact_auroc([0, 1], [1, 2]) == 0.875
    positive, negative = [-2.0, -1.0, 0.0, 1.0], [0.0, 1.0, 2.0, 3.0]
    groups = ["a", "b", "c", "d"]
    a = cluster_bootstrap_auroc(positive, negative, groups, groups, n_boot=20)
    assert a == cluster_bootstrap_auroc(positive, negative, groups, groups, n_boot=20)
    cal = calibrate_threshold_split_half(positive, negative, groups, groups)
    assert cal == calibrate_threshold_split_half(positive, negative, groups, groups)


def test_grpo_eos_and_abstention_reward():
    mask = compute_completion_mask(torch.tensor([[3, 2, 4], [5, 6, 2]]), [2])
    assert mask.tolist() == [[True, True, False], [True, True, True]]
    assert (
        compute_grpo_abstention_reward("Unknown", is_unanswerable=False, gold_answers=["blue"])[0]
        == 0
    )
    assert (
        compute_grpo_abstention_reward("blue", is_unanswerable=False, gold_answers=["blue"])[0] == 1
    )


def test_grpo_mixed_rewards_drive_opposite_updates():
    from recipes.text.grpo_loss import grpo_sequence_loss_and_kl

    logits = torch.zeros(4, 1, 3, requires_grad=True)
    loss, kl = grpo_sequence_loss_and_kl(
        logits,
        logits.detach().clone(),
        torch.zeros(4, 1, dtype=torch.long),
        torch.ones(4, 1, dtype=torch.bool),
        torch.tensor([1.0, 0.0, -1.0, 0.0]),
        kl_beta=0.04,
    )
    loss.backward()
    assert kl.item() == 0
    assert logits.grad[0, 0, 0] < 0 < logits.grad[2, 0, 0]
    assert not logits.grad[[1, 3]].any()
