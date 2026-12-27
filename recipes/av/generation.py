from __future__ import annotations
from contextlib import contextmanager
from collections.abc import Iterator
import torch
from torch import nn


@contextmanager
def last_token_logits(thinker: nn.Module) -> Iterator[list[int]]:
    if thinker.training or not torch.is_inference_mode_enabled():
        raise RuntimeError("last-token projection is restricted to eval + torch.inference_mode")
    head = thinker.lm_head
    if type(head) is not nn.Linear:
        raise TypeError(f"expected the Qwen linear lm_head, got {type(head).__name__}")
    projected_lengths: list[int] = []

    def select_last(module: nn.Module, args: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor]:
        if module.training or torch.is_grad_enabled():
            raise RuntimeError("generation projection must never run with gradients")
        if len(args) != 1 or args[0].ndim != 3 or args[0].shape[1] < 1:
            raise ValueError("expected lm_head input [batch, sequence, hidden]")
        projected_lengths.append(int(args[0].shape[1]))
        return (args[0][:, -1:, :],)

    handle = head.register_forward_pre_hook(select_last)
    try:
        yield projected_lengths
        if not projected_lengths:
            raise RuntimeError("generation did not execute the expected Qwen lm_head")
    finally:
        handle.remove()
