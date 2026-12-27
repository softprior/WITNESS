"""Decision positions, FP32 arithmetic and conditional answer gradients."""

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from reference_losses import np_abstention_log_odds, np_conditional_answer_nll
from witness import conditional_answer_loss, step0_margin
from witness.losses import continuation_only_ce_per_row, standard_masked_ce_per_row
from witness.margins import (
    extract_step0_logits_and_targets,
    find_first_supervised_positions,
)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("candidates", [None, [0, 2, 4]])
def test_margin_matches_independent_fp64_formula(dtype, candidates):
    logits = torch.tensor([[0.2, -2.0, 0.3, 4.0, 1.5], [-3.0, 2.5, 1.1, 0.2, -0.1]], dtype=dtype)
    result = step0_margin(logits, 4, candidates)
    expected = np_abstention_log_odds(logits.float().numpy(), 4, candidates)
    assert result.dtype == torch.float32
    np.testing.assert_allclose(result.numpy(), expected, atol=3e-7, rtol=3e-7)


def test_step_zero_is_before_first_supervised_label_with_padding():
    labels = torch.tensor([[-100, -100, 2, 3, -100], [-100, -100, -100, 1, 4]])
    logits = torch.arange(2 * 5 * 7).reshape(2, 5, 7)
    selected, targets, positions = extract_step0_logits_and_targets(logits, labels)
    torch.testing.assert_close(positions, torch.tensor([1, 2]))
    torch.testing.assert_close(targets, torch.tensor([2, 1]))
    torch.testing.assert_close(selected, torch.stack([logits[0, 1], logits[1, 2]]))


@pytest.mark.parametrize(
    "labels", [torch.tensor([-100, 1]), torch.tensor([[-100, -100]]), torch.tensor([[2, -100]])]
)
def test_missing_causal_target_is_rejected(labels):
    with pytest.raises(ValueError):
        find_first_supervised_positions(labels)


def test_margin_rejects_only_abstention_candidate():
    with pytest.raises(ValueError, match="non-unk"):
        step0_margin(torch.zeros(2, 5), 4, [4])


@pytest.mark.parametrize("candidates", [None, [0, 1, 2, 4]])
def test_conditional_loss_uses_token_mean_and_zero_abstention_gradient(candidates):
    torch.manual_seed(17)
    logits = torch.randn(2, 5, 5, requires_grad=True)
    labels = torch.tensor([[-100, -100, 1, 3, -100], [-100, -100, -100, 2, -100]])
    actual = conditional_answer_loss(logits, labels, 4, candidate_token_ids=candidates)
    first = np_conditional_answer_nll(logits[0, 1].detach().numpy(), 1, 4, candidates)
    continuation = F.cross_entropy(logits[0, 2].unsqueeze(0), torch.tensor([3]))
    second = np_conditional_answer_nll(logits[1, 2].detach().numpy(), 2, 4, candidates)
    expected = torch.tensor([(first + float(continuation.detach())) / 2, second])
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
    actual.sum().backward()
    assert logits.grad[0, 1, 4] == 0
    assert logits.grad[1, 2, 4] == 0
    assert logits.grad[0, 2, 4] > 0  # Later tokens retain ordinary language-model CE.
    assert torch.count_nonzero(logits.grad[:, -1]) == 0


def test_conditional_loss_rejects_abstention_or_out_of_candidate_target():
    logits = torch.zeros(1, 3, 5)
    with pytest.raises(ValueError, match="target is unk"):
        conditional_answer_loss(logits, torch.tensor([[-100, -100, 4]]), 4)
    with pytest.raises(ValueError, match="not in non-unk candidates"):
        conditional_answer_loss(
            logits, torch.tensor([[-100, -100, 3]]), 4, candidate_token_ids=[0, 1, 4]
        )


def test_standard_and_continuation_ce_use_distinct_token_counts():
    torch.manual_seed(39)
    logits = torch.randn(2, 5, 6, requires_grad=True)
    labels = torch.tensor([[-100, 1, 2, -100, 3], [-100, -100, 4, -100, -100]])
    per_token = F.cross_entropy(
        logits[:, :-1].reshape(-1, 6), labels[:, 1:].reshape(-1), reduction="none"
    ).reshape(2, 4)
    expected_standard = torch.stack([per_token[0].sum() / 3, per_token[1].sum()])
    expected_continuation = torch.stack(
        [(per_token[0, 1] + per_token[0, 3]) / 2, per_token[1].sum() * 0]
    )
    torch.testing.assert_close(standard_masked_ce_per_row(logits, labels), expected_standard)
    actual = continuation_only_ce_per_row(logits, labels)
    torch.testing.assert_close(actual, expected_continuation)
    actual.sum().backward()
    assert torch.count_nonzero(logits.grad[0, 0]) == 0
    assert torch.count_nonzero(logits.grad[1]) == 0


def test_single_token_continuation_is_zero_and_empty_ce_is_rejected():
    logits = torch.randn(2, 3, 5)
    labels = torch.tensor([[-100, 1, -100], [-100, -100, 2]])
    torch.testing.assert_close(continuation_only_ce_per_row(logits, labels), torch.zeros(2))
    with pytest.raises(ValueError, match="zero supervised"):
        standard_masked_ce_per_row(logits, torch.full((2, 3), -100))
