"""CPU tests for the paired training objectives and schedule."""

from types import SimpleNamespace
import copy
import torch
import pytest
from witness.losses import conditional_answer_loss, witness_pool_loss, standard_masked_ce_per_row
from witness.margins import extract_step0_logits_and_targets, step0_margin
from recipes.text.pool_step import backward_pool_step
from recipes.text.data_collate import _collate_right_pad
from recipes.text.ce import backward_ce_step
from recipes.text.schedule import build_schedule


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(11, 6)
        self.head = torch.nn.Linear(6, 11)

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.head(self.embed(input_ids)))


def config(**overrides):
    values = dict(
        arm="witness",
        seed=42,
        epochs=2,
        pairs_per_step=2,
        micro_batch_pairs=1,
        max_steps=0,
        lambda_disc=1.7,
        within_weight=0.5,
        margin=2.0,
    )
    return SimpleNamespace(**(values | overrides))


def sample_rows(extra):
    rows = [
        (([3, 4, 5], [-100, -100, 5]), False),
        (([6, 4, 1], [-100, -100, 1]), True),
        (([7, 8, 9, 5], [-100, -100, 9, 5]), False),
        (([8, 9, 1], [-100, -100, 1]), True),
    ]
    if extra:
        rows += [(([2, 3, 5], [-100, -100, 5]), False), (([5, 3, 5], [-100, -100, 5]), False)]
    return rows


@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("arm", ["witness", "syncce"])
def test_full_step_pool_matches_retained_graph(extra, arm):
    torch.manual_seed(3)
    actual = TinyLM()
    reference = copy.deepcopy(actual)
    rows = sample_rows(extra)
    args = config(arm=arm)
    common = dict(model=actual, pad_id=0, device=torch.device("cpu"))
    if arm == "witness":
        report = backward_pool_step(rows, abstain_id=1, args=args, **common)
    else:
        report = backward_ce_step(rows, micro_batch_pairs=1, **common)
    ids, mask, labels = _collate_right_pad([r[0] for r in rows], 0, torch.device("cpu"))
    logits = reference(input_ids=ids).logits
    step0, _, _ = extract_step0_logits_and_targets(logits, labels)
    margins = step0_margin(step0, 1)
    pos = [i for i, r in enumerate(rows) if not r[1]]
    neg = [i for i, r in enumerate(rows) if r[1]]
    answer = conditional_answer_loss(logits[pos], labels[pos], 1).mean()
    pool = args.lambda_disc * witness_pool_loss(margins[pos], margins[neg], margin=2.0)
    if arm == "syncce":
        loss = standard_masked_ce_per_row(logits, labels).mean()
    else:
        loss = answer + pool
    loss.backward()
    assert report["loss"] == pytest.approx(float(loss.detach()), abs=2e-6)
    for left, right in zip(actual.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(left.grad, right.grad, atol=2e-6, rtol=2e-5)


def test_schedule_matches_across_arms():
    paired = build_schedule(8, config(max_steps=3))
    assert len(paired) == 3 and all(len(step) == 2 for step in paired)
    assert paired == build_schedule(8, config(arm="syncce", max_steps=3))
    with pytest.raises(ValueError):
        build_schedule(1, config())


def test_context_truncation_stops_when_prompt_cannot_fit():
    from recipes.text.data_collate import _encode_chat_pair

    class OversizedTokenizer:
        def apply_chat_template(self, *args, **kwargs):
            return "long"

        def encode(self, text, **kwargs):
            return list(range(100))

    tok = OversizedTokenizer()
    with pytest.raises(ValueError, match="cannot fit"):
        _encode_chat_pair(tok, "short", "long question", "answer", max_length=20)


def test_configuration_flags_override_file(tmp_path):
    import json
    from recipes.text.train import parse_args

    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(dict(train_pairs="data.jsonl", output_dir="run", lr=0.001, arm="syncce"))
    )
    args = parse_args(["train", "--config", str(path), "--lr", ".002"])
    assert args.lr == 0.002 and args.arm == "syncce"
