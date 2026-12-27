"""Check complete-step objectives against an independent full-graph calculation."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from recipes.av.objectives import StepContext, backward_step


class ToyThinker(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.Embedding(32, 4 * 9)
        self.drop = nn.Dropout(0.2)

    def forward(self, input_ids, **kwargs):
        values = self.drop(self.table(input_ids[:, 0])).reshape(-1, 4, 9)
        return SimpleNamespace(logits=values)


class ToyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.thinker = ToyThinker()


def fixture(arm):
    args = SimpleNamespace(
        arm=arm,
        families_per_step=2,
        globals_per_step=1,
        margin=2.0,
        within_weight=0.5,
        lambda_disc=0.7,
    )
    items = []
    row = 0
    for fmt in ("mcq5_with_E", "open_ended"):
        views = {}
        for name in ("local_positive", "displaced_window", "positive", "muted_audio_full_video"):
            target = (
                (4 if fmt == "mcq5_with_E" else 8)
                if name in {"displaced_window", "muted_audio_full_video"}
                else 1
            )
            views[name] = (
                {"input_ids": torch.tensor([[row, 0, 0, 0]])},
                torch.tensor([[-100, target, 2, 3]]),
            )
            row += 1
        items.append(dict(kind="family", family_id=fmt, format_type=fmt, views=views))
    items.append(
        dict(
            kind="global",
            format_type="open_ended",
            prepared=(
                {"input_ids": torch.tensor([[row, 0, 0, 0]])},
                torch.tensor([[-100, 1, 2, 3]]),
            ),
        )
    )
    return args, items


def full_graph(ctx, items):
    """Compute directly from logits. Each toy view has three supervised tokens."""
    n_families = sum(item["kind"] == "family" for item in items)
    n_globals = len(items) - n_families
    n_pairs = 2 * n_families
    n_answers = n_pairs + n_globals
    n_views = 2 * n_pairs + n_globals
    terms, pools = [], {}
    for item in items:
        fmt = item["format_type"]
        choices = 5 if fmt == "mcq5_with_E" else 9
        if item["kind"] == "global":
            views = [item["prepared"]]
        else:
            views = [
                item["views"][name]
                for name in (
                    "local_positive",
                    "displaced_window",
                    "positive",
                    "muted_audio_full_video",
                )
            ]
        for index, prepared in enumerate(views):
            logits, labels = ctx.run(prepared)
            scores, targets = logits[0, :-1].float(), labels[0, 1:]
            if ctx.args.arm == "syncce":
                terms.append(F.cross_entropy(scores, targets) / n_views)
                continue

            answers = scores[0, : choices - 1]
            if item["kind"] == "family":
                margin = scores[0, choices - 1] - torch.logsumexp(answers, dim=0)
                pools.setdefault(fmt, []).append(margin)
            later = F.cross_entropy(scores[1:], targets[1:], reduction="sum")
            if index % 2 == 0:
                first = F.cross_entropy(answers, targets[0])
                terms.append((first + later) / len(targets) / n_answers)
            else:
                terms.append(0.25 * later / (len(targets) - 1) / n_pairs)

    for margins in pools.values():
        mp, mn = torch.stack(margins).reshape(-1, 2).unbind(dim=1)
        within = F.softplus(ctx.args.margin - (mn - mp)).mean()
        losses = F.softplus(ctx.args.margin - (mn[:, None] - mp[None, :]))
        cross = losses[~torch.eye(len(mp), dtype=torch.bool)].mean()
        disc = ctx.args.within_weight * within + (1 - ctx.args.within_weight) * cross
        terms.append(ctx.args.lambda_disc * len(mp) / n_pairs * disc)
    return sum(terms)


@pytest.mark.parametrize("arm", ["syncce", "witness"])
def test_complete_step_matches_full_graph_and_rng(arm):
    torch.manual_seed(7)
    model = ToyModel()
    reference = deepcopy(model)
    args, items = fixture(arm)
    context = StepContext(model, "cpu", args, list(range(5)), 8)
    expected_context = StepContext(reference, "cpu", args, list(range(5)), 8)
    torch.manual_seed(19)
    report = backward_step(context, items)
    actual_rng = torch.get_rng_state()
    torch.manual_seed(19)
    expected = full_graph(expected_context, items)
    expected.backward()
    assert report["loss"] == pytest.approx(float(expected.detach()), abs=2e-6)
    assert torch.equal(actual_rng, torch.get_rng_state())
    for actual, wanted in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(actual.grad, wanted.grad, rtol=2e-5, atol=2e-7)
        with torch.no_grad():
            actual.add_(actual.grad, alpha=-0.01)
            wanted.add_(wanted.grad, alpha=-0.01)
        torch.testing.assert_close(actual, wanted, rtol=2e-6, atol=2e-7)
