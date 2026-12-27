"""Pool formulas, asymmetric priors and exact threshold invariants."""

import numpy as np
import pytest
import torch

from reference_losses import (
    np_paired_dpo_loss,
    np_tifisher_batch_loss,
    np_tipool_batch_loss,
)
from witness import pool_loss_components, witness_pool_loss
from recipes.text.ablation_losses import (
    paired_dpo_step0_loss,
    within_pair_loss,
    pairwise_tifisher_loss,
)


@pytest.mark.parametrize("n_pos,n_neg", [(1, 1), (2, 1), (3, 3), (7, 3)])
@pytest.mark.parametrize("weight", [0.0, 0.5, 1.0])
def test_pool_matches_independent_reference_for_imbalanced_priors(n_pos, n_neg, weight):
    mp = torch.linspace(-3, 2, n_pos)
    mn = torch.linspace(-1, 4, n_neg)
    expected = np_tipool_batch_loss(mp.numpy(), mn.numpy(), margin=1.7, within_weight=weight)
    actual = pool_loss_components(mp, mn, margin=1.7, within_weight=weight)
    np.testing.assert_allclose([float(x) for x in actual], expected, rtol=2e-6, atol=2e-7)
    torch.testing.assert_close(
        witness_pool_loss(mp, mn, margin=1.7, within_weight=weight), actual[0]
    )


@pytest.mark.parametrize("n_pos,n_neg", [(0, 0), (2, 0), (1, 2)])
def test_pool_rejects_missing_or_unpaired_positives(n_pos, n_neg):
    with pytest.raises(ValueError, match="len"):
        witness_pool_loss(torch.zeros(n_pos), torch.zeros(n_neg))


@pytest.mark.parametrize("sizes", [(1, 1), (4, 4), (9, 3)])
def test_pool_has_no_common_threshold_gradient(sizes):
    torch.manual_seed(5)
    mp = torch.randn(sizes[0], requires_grad=True)
    mn = torch.randn(sizes[1], requires_grad=True)
    bias = torch.tensor(0.7, requires_grad=True)
    loss = witness_pool_loss(mp, mn)
    shifted = witness_pool_loss(mp + bias, mn + bias)
    torch.testing.assert_close(loss, shifted)
    pos_grad, neg_grad, shift_grad = torch.autograd.grad(shifted, (mp, mn, bias))
    assert abs(float(shift_grad)) < 2e-7
    assert abs(float(pos_grad.sum() + neg_grad.sum())) < 2e-7
    assert bool((pos_grad >= 0).all())
    assert bool((neg_grad <= 0).all())


def test_extra_positives_receive_cross_pool_gradients():
    positives = torch.tensor([-2.0, -1.0, 0.3, 1.7], requires_grad=True)
    negatives = torch.tensor([1.0, 2.0], requires_grad=True)
    total, within, cross = pool_loss_components(positives, negatives, within_weight=0.3)
    torch.testing.assert_close(total, 0.3 * within + 0.7 * cross)
    grad = torch.autograd.grad(total, positives)[0]
    assert bool((grad[2:] > 0).all())


def test_single_pair_reduces_to_pair_objective_without_half_weight():
    positive, negative = torch.tensor([0.2]), torch.tensor([-1.3])
    total, within, cross = pool_loss_components(positive, negative, within_weight=0.1)
    torch.testing.assert_close(total, within_pair_loss(positive, negative).mean())
    torch.testing.assert_close(within, total)
    assert float(cross) == 0.0


def test_scientific_baselines_match_their_independent_formulas():
    mp = torch.tensor([-1.0, 0.5, 1.3])
    mn = torch.tensor([0.2, 2.2, 3.1])
    pr, nr = mp + 0.1, mn - 0.2
    expected_fisher = np_tifisher_batch_loss(mp.numpy(), mn.numpy(), lambda_var=0.4)
    actual_fisher = pairwise_tifisher_loss(mp, mn, lambda_var=0.4)
    np.testing.assert_allclose([float(x) for x in actual_fisher], expected_fisher, rtol=1e-6)
    expected_dpo = np_paired_dpo_loss(mp.numpy(), mn.numpy(), pr.numpy(), nr.numpy())
    np.testing.assert_allclose(
        paired_dpo_step0_loss(mp, mn, pr, nr).numpy(), expected_dpo, rtol=1e-6
    )
