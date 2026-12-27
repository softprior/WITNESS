"""Small, download-free two-pass smoke test on CPU or one CUDA device."""

from __future__ import annotations

import argparse
import json

import torch
from torch import nn

from witness import TwoPassWitnessStep, witness_pool_loss


def run(device: str = "cpu", steps: int = 3) -> dict:
    if steps < 1:
        raise ValueError("steps must be positive")
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; use --device cpu")
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Dropout(0.1), nn.Linear(16, 1)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batches = [torch.randn(4, 8, device=device) for _ in range(3)]

    def forward(batch):
        margins = model(batch).squeeze(-1).float()
        # A small differentiable local term demonstrates full-step normalization.
        local_loss = margins[::2].square().sum() / (2 * len(batches))
        return margins, local_loss

    def pool(margins):
        return witness_pool_loss(margins[::2], margins[1::2])

    report = None
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        report = TwoPassWitnessStep().backward(batches, forward=forward, pool_loss=pool)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return {
        "device": str(device),
        "steps": steps,
        "loss": report.loss,
        "microbatches": report.microbatches,
        "margins": report.margins,
        "scope": "synthetic algorithm smoke; not a language-model experiment",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(run(args.device, args.steps), indent=2))


if __name__ == "__main__":
    main()
