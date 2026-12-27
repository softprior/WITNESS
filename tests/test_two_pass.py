"""Real Torch full-graph comparisons for gradients, RNG state and updates."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from witness import (
    TwoPassWitnessStep,
    conditional_answer_loss,
    step0_margin,
    witness_pool_loss,
)
from witness.margins import extract_step0_logits_and_targets


class TinyCausalModel(nn.Module):
    def __init__(self, dropout=0.0, use_checkpoint=False):
        super().__init__()
        self.input = nn.Linear(4, 9)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(9, 6)
        self.use_checkpoint = use_checkpoint

    def block(self, features):
        return self.head(self.dropout(torch.tanh(self.input(features))))

    def forward(self, features):
        if self.use_checkpoint and torch.is_grad_enabled():
            return checkpoint(self.block, features, use_reentrant=False, preserve_rng_state=True)
        return self.block(features)


def problem(n_pos=4, n_neg=3):
    generator = torch.Generator().manual_seed(19)
    features = torch.randn(n_pos + n_neg, 4, 4, generator=generator)
    labels = torch.full((n_pos + n_neg, 4), -100, dtype=torch.long)
    labels[:, 2] = torch.arange(n_pos + n_neg) % 4
    labels[:, 3] = 3
    return features, labels


def adapter(model, features, labels, n_pos):
    def forward(indices):
        logits = model(features[indices])
        step_logits, _, _ = extract_step0_logits_and_targets(logits, labels[indices])
        margins = step0_margin(step_logits, 5)
        selected = indices < n_pos
        if bool(selected.any()):
            local = (
                conditional_answer_loss(logits[selected], labels[indices][selected], 5).sum()
                / n_pos
            )
        else:
            local = logits.sum() * 0.0
        return margins, local

    return forward


def pool(n_pos):
    return lambda margins: 0.7 * witness_pool_loss(margins[:n_pos], margins[n_pos:], margin=1.3)


def full_graph(microbatches, forward, pool_loss):
    terms = [forward(batch) for batch in microbatches]
    local = torch.stack([term[1] for term in terms]).sum()
    pooled = pool_loss(torch.cat([term[0] for term in terms]))
    objective = local + pooled
    objective.backward()
    return float(objective.detach()), torch.get_rng_state().clone()


@pytest.mark.parametrize(
    "n_pos,n_neg,parts", [(3, 3, [2, 1, 3]), (5, 2, [1, 3, 2, 1]), (1, 1, [1, 1])]
)
@pytest.mark.parametrize("dropout,checkpointed", [(0.0, False), (0.35, False), (0.35, True)])
@pytest.mark.parametrize("optimizer_type", [torch.optim.SGD, torch.optim.AdamW])
def test_full_graph_and_two_pass_have_equal_gradients_updates_and_rng(
    n_pos, n_neg, parts, dropout, checkpointed, optimizer_type
):
    torch.manual_seed(42)
    expected_model = TinyCausalModel(dropout, checkpointed).train()
    actual_model = deepcopy(expected_model)
    features, labels = problem(n_pos, n_neg)
    microbatches = list(torch.arange(n_pos + n_neg).split(parts))
    expected_optimizer = optimizer_type(expected_model.parameters(), lr=0.01)
    actual_optimizer = optimizer_type(actual_model.parameters(), lr=0.01)
    initial_rng = torch.get_rng_state().clone()
    expected, final_rng = full_graph(
        microbatches, adapter(expected_model, features, labels, n_pos), pool(n_pos)
    )
    torch.set_rng_state(initial_rng)
    report = TwoPassWitnessStep().backward(
        iter(microbatches),
        forward=adapter(actual_model, features, labels, n_pos),
        pool_loss=pool(n_pos),
    )
    assert report.loss == pytest.approx(expected, abs=5e-7, rel=1e-6)
    assert report.loss == report.local_loss + report.pool_loss
    assert report.microbatches == len(parts)
    assert report.margins == n_pos + n_neg
    assert torch.equal(final_rng, torch.get_rng_state())
    for actual, expected_parameter in zip(
        actual_model.parameters(), expected_model.parameters(), strict=True
    ):
        torch.testing.assert_close(actual.grad, expected_parameter.grad, rtol=3e-5, atol=4e-7)
    actual_optimizer.step()
    expected_optimizer.step()
    for actual, expected_parameter in zip(
        actual_model.parameters(), expected_model.parameters(), strict=True
    ):
        torch.testing.assert_close(actual, expected_parameter, rtol=3e-5, atol=5e-7)


def test_deterministic_gradient_is_invariant_to_microbatch_partition():
    torch.manual_seed(3)
    reference_model = TinyCausalModel()
    features, labels = problem()
    full_graph([torch.arange(7)], adapter(reference_model, features, labels, 4), pool(4))
    for sizes in ([1] * 7, [3, 4], [2, 1, 4]):
        model = deepcopy(reference_model)
        model.zero_grad(set_to_none=True)
        TwoPassWitnessStep().backward(
            list(torch.arange(7).split(sizes)),
            forward=adapter(model, features, labels, 4),
            pool_loss=pool(4),
        )
        for actual, expected in zip(model.parameters(), reference_model.parameters(), strict=True):
            torch.testing.assert_close(actual.grad, expected.grad, rtol=3e-5, atol=3e-7)


def test_accumulates_existing_gradients_without_owning_optimizer():
    parameter = nn.Parameter(torch.tensor(0.4))
    parameter.grad = torch.tensor(3.0)
    report = TwoPassWitnessStep().backward(
        [torch.tensor([1.0]), torch.tensor([2.0])],
        forward=lambda x: (parameter * x, parameter.square() / 2),
        pool_loss=lambda margins: margins.square().sum(),
    )
    assert float(parameter.detach()) == pytest.approx(0.4)
    assert float(parameter.grad) == pytest.approx(3 + 2 * 0.4 + 2 * 0.4 * (1 + 4))
    assert report.loss == pytest.approx(0.4**2 + (0.4**2 + 0.8**2))


def test_report_is_true_loss_rather_than_linearized_surrogate():
    parameter = nn.Parameter(torch.tensor([0.2, -0.4]))
    report = TwoPassWitnessStep().backward(
        [None],
        forward=lambda _: (parameter * 2, parameter.sum() * 0),
        pool_loss=lambda margins: torch.exp(margins).sum(),
    )
    assert report.loss == pytest.approx(float(torch.exp(parameter.detach() * 2).sum()))
    torch.testing.assert_close(parameter.grad, 2 * torch.exp(parameter.detach() * 2))


def test_empty_step_rejected():
    with pytest.raises(ValueError, match="at least one"):
        TwoPassWitnessStep().backward([], forward=lambda _: None, pool_loss=lambda _: None)


@pytest.mark.parametrize(
    "terms",
    [
        (torch.ones(1, 2), torch.tensor(0.0)),
        (torch.empty(0), torch.tensor(0.0)),
        (torch.tensor([1]), torch.tensor(0.0)),
        (torch.ones(1), torch.ones(1)),
        (torch.ones(1), 0.0),
    ],
)
def test_adapter_contract_checked(terms):
    with pytest.raises(ValueError):
        TwoPassWitnessStep().backward(
            [None], forward=lambda _: terms, pool_loss=lambda margin: margin.sum()
        )


def test_nonfinite_forward_is_rejected():
    with pytest.raises(FloatingPointError, match="non-finite"):
        TwoPassWitnessStep().backward(
            [None],
            forward=lambda _: (torch.tensor([float("nan")]), torch.tensor(0.0)),
            pool_loss=lambda x: x.sum(),
        )


def test_mutating_forward_is_rejected_before_backward():
    parameter = nn.Parameter(torch.ones(1))
    counter = 0

    def changing_forward(_):
        nonlocal counter
        counter += 1
        return parameter * counter, parameter.sum() * 0

    with pytest.raises(RuntimeError, match="Replay values changed"):
        TwoPassWitnessStep().backward(
            [None], forward=changing_forward, pool_loss=lambda margin: margin.square().sum()
        )
    assert parameter.grad is None


def test_random_pool_is_rejected_and_first_pass_rng_restored():
    parameter = nn.Parameter(torch.ones(1))
    torch.manual_seed(123)
    initial_rng = torch.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="random numbers"):
        TwoPassWitnessStep().backward(
            [None],
            forward=lambda _: (parameter * 1, parameter.sum() * 0),
            pool_loss=lambda margin: margin.square().sum() + torch.rand(()),
        )
    assert torch.equal(initial_rng, torch.get_rng_state())


def test_backward_requires_autograd_and_valid_tolerances():
    with torch.no_grad(), pytest.raises(RuntimeError, match="autograd enabled"):
        TwoPassWitnessStep().backward([None], forward=lambda _: None, pool_loss=lambda _: None)
    for invalid in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            TwoPassWitnessStep(replay_atol=invalid)


@pytest.mark.parametrize(
    "pool_loss,exception,match",
    [
        (lambda margins: margins, ValueError, "scalar Tensor"),
        (lambda margins: margins.sum() * float("inf"), FloatingPointError, "non-finite objective"),
        (lambda margins: margins.sum().detach(), ValueError, "differentiable"),
        (lambda margins: margins.sqrt().sum(), FloatingPointError, "non-finite margin gradients"),
    ],
)
def test_invalid_pool_fails_before_parameter_backward(pool_loss, exception, match):
    parameter = nn.Parameter(torch.zeros(1))
    with pytest.raises(exception, match=match):
        TwoPassWitnessStep().backward(
            [None], forward=lambda _: (parameter * 1, parameter.sum() * 0), pool_loss=pool_loss
        )
    assert parameter.grad is None


def test_grad_mode_dependent_shape_is_rejected():
    parameter = nn.Parameter(torch.ones(2))

    def unstable_shape(_):
        size = 2 if torch.is_grad_enabled() else 1
        return parameter[:size] * 1, parameter.sum() * 0

    with pytest.raises(RuntimeError, match="Replay shape"):
        TwoPassWitnessStep().backward(
            [None], forward=unstable_shape, pool_loss=lambda margins: margins.square().sum()
        )


def test_local_loss_replay_is_checked_separately_from_margins():
    parameter = nn.Parameter(torch.ones(1))

    def unstable_local(_):
        multiplier = 2 if torch.is_grad_enabled() else 1
        return parameter * 1, parameter.sum() * multiplier

    with pytest.raises(RuntimeError, match="Replay values changed"):
        TwoPassWitnessStep().backward(
            [None], forward=unstable_local, pool_loss=lambda margins: margins.square().sum()
        )


def test_explicit_replay_tolerance_handles_roundoff_only():
    parameter = nn.Parameter(torch.ones(1))

    def roundoff_forward(_):
        perturbation = 2e-7 if torch.is_grad_enabled() else 0
        return parameter + perturbation, parameter.sum() * 0

    report = TwoPassWitnessStep(replay_atol=1e-6).backward(
        [None], forward=roundoff_forward, pool_loss=lambda margins: margins.square().sum()
    )
    assert report.pool_loss == 1.0
    torch.testing.assert_close(parameter.grad, torch.tensor([2.0]))
