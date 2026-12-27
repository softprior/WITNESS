"""AdamW updates for trainable adapters."""

import math

import torch


class TrainingOptimizer:
    def __init__(self, model, *, lr: float):
        self.trainable = [p for p in model.parameters() if p.requires_grad]
        if not self.trainable:
            raise ValueError("No trainable parameters")
        self.optimizer = torch.optim.AdamW(
            self.trainable, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
        )

    def zero_grad(self, lr):
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.zero_grad(set_to_none=True)

    def step(self, loss: float) -> float:
        norm = float(torch.nn.utils.clip_grad_norm_(self.trainable, 1.0).item())
        if not math.isfinite(norm) or not math.isfinite(loss):
            raise RuntimeError("Non-finite training loss or gradient")
        self.optimizer.step()
        return norm
