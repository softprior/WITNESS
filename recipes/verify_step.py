"""Compare one WITNESS step to a retained graph on synthetic data with dropout."""

import argparse
import json
from copy import deepcopy

import torch
from torch import nn

from witness import TwoPassWitnessStep, conditional_answer_loss, step0_margin, witness_pool_loss
from witness.margins import extract_step0_logits_and_targets


def _check(actual, expected):
    torch.testing.assert_close(actual, expected, atol=5e-7, rtol=3e-5)
    return float((actual.detach() - expected.detach()).abs().max())


def _pool(margins):
    return witness_pool_loss(margins[::2], margins[1::2])


def _verify(device, devices):
    model = nn.Sequential(nn.Linear(4, 9), nn.Tanh(), nn.Dropout(0.3), nn.Linear(9, 6)).to(device)
    reference = deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=0.001)

    # Alternate evidence-present and evidence-removed views. Token 5 means abstain.
    features = torch.randn(6, 4, 4, device=device)
    labels = torch.full((6, 4), -100, dtype=torch.long, device=device)
    labels[::2, 2:] = torch.tensor([[0, 1], [2, 3], [3, 4]], device=device)
    labels[1::2, 2] = 5
    batches = [slice(0, 4), slice(4, 6)]
    n_pairs = len(labels) // 2

    def forward(network, batch):
        logits = network(features[batch])
        targets = labels[batch]
        first, _, _ = extract_step0_logits_and_targets(logits, targets)
        answers = conditional_answer_loss(logits[::2], targets[::2], unk_token_id=5)
        return step0_margin(first, unk_token_id=5), answers.sum() / n_pairs

    # Rewind only after the full reference step so dropout draws match microbatch by microbatch.
    with torch.random.fork_rng(devices=devices):
        terms = [forward(reference, batch) for batch in batches]
        margins = torch.cat([scores for scores, _ in terms])
        objective = sum(local for _, local in terms) + _pool(margins)
        objective.backward()
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state(0) if devices else None

    observed = []

    def pool(scores):
        observed.append(scores.detach())
        return _pool(scores)

    report = TwoPassWitnessStep().backward(
        batches, forward=lambda batch: forward(model, batch), pool_loss=pool
    )
    if not torch.equal(cpu_state, torch.get_rng_state()) or (
        devices and not torch.equal(cuda_state, torch.cuda.get_rng_state(0))
    ):
        raise RuntimeError("Two-pass RNG state differs from the retained graph")

    torch.testing.assert_close(report.loss, objective.item(), atol=5e-7, rtol=1e-6)
    margin_error = _check(observed[0], margins)
    parameters = list(zip(model.parameters(), reference.parameters(), strict=True))
    gradient_error = max(_check(a.grad, b.grad) for a, b in parameters)
    reference_optimizer.step()
    optimizer.step()
    parameter_error = max(_check(a, b) for a, b in parameters)
    return {
        "scope": "one synthetic FP32 step with dropout and AdamW",
        "device": str(device),
        "microbatches": report.microbatches,
        "margins": report.margins,
        "loss": report.loss,
        "loss_abs_error": abs(report.loss - objective.item()),
        "margin_max_abs_error": margin_error,
        "gradient_max_abs_error": gradient_error,
        "parameter_max_abs_error": parameter_error,
        "rng_match": True,
    }


def run(device="cpu"):
    if device not in {"cpu", "cuda:0"}:
        raise ValueError("Choose cpu or cuda:0")
    devices = [0] if device == "cuda:0" else []
    if devices and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(42)
        if devices:
            with torch.cuda.device(0):
                torch.cuda.manual_seed(42)
        return _verify(device, devices)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu")
    print(json.dumps(run(parser.parse_args().device), indent=2))
