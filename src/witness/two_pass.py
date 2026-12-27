"""Replay a logical step without retaining its model activation graphs.

A forward adapter returns a one-dimensional margin vector and a scalar local
loss. The local loss must already carry its full-step normalization. The pool
callback consumes every margin in order and returns one scalar objective.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from ._rng import RNGState
from ._types import StepReport

Forward = Callable[[Any], tuple[Tensor, Tensor]]
PoolLoss = Callable[[Tensor], Tensor]


@dataclass(frozen=True)
class _ReplayBatch:
    value: Any
    rng: RNGState
    margins: Tensor
    local_loss: float


def _check_terms(terms: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
    if not isinstance(terms, tuple) or len(terms) != 2:
        raise TypeError("forward must return (one-dimensional margins, scalar local_loss)")
    margins, local_loss = terms
    if not isinstance(margins, Tensor) or margins.ndim != 1 or margins.numel() == 0:
        raise ValueError("forward margins must be a nonempty one-dimensional Tensor")
    if not margins.is_floating_point():
        raise ValueError("forward margins must have a floating-point dtype")
    if not isinstance(local_loss, Tensor) or local_loss.ndim != 0:
        raise ValueError("forward local_loss must be a scalar Tensor")
    if local_loss.device != margins.device:
        raise ValueError("margins and local_loss must use the same device")
    if not bool(torch.isfinite(margins).all()) or not bool(torch.isfinite(local_loss)):
        raise FloatingPointError("forward produced a non-finite margin or local loss")
    return margins.float(), local_loss


class TwoPassWitnessStep:
    """Accumulate exact chain-rule gradients through a full-step scalar pool.

    This object does not clear gradients, clip them, update the optimizer or own
    the model. Call it after ``optimizer.zero_grad`` and before clipping/step.
    If it raises after some replay batches, discard the partial gradients with
    ``optimizer.zero_grad``; never step the optimizer after a failed call.

    ``forward`` must be replayable: fixed inputs, model parameters, train/eval
    mode and buffers. It may use Torch dropout; CPU and initialized CUDA RNG
    states are replayed. Do not perform random data augmentation, update running
    statistics, or change parameters in the callback. ``pool_loss`` must be a
    deterministic scalar function of its argument only, with no trainable
    parameters of its own. This interface is not a distributed pool collective.

    Model activation storage is bounded by one microbatch. Host inputs, saved
    RNG states and margins grow with the logical step; a dense pair pool still
    uses quadratic scalar storage. Keep input microbatches on the host when
    their combined device storage would dominate activation memory.

    Replay validation is exact by default. Nonzero tolerances are an explicit
    opt-in for a separately validated numerical backend, not a new guarantee.
    """

    def __init__(self, *, replay_atol: float = 0.0, replay_rtol: float = 0.0) -> None:
        if (
            not math.isfinite(replay_atol)
            or not math.isfinite(replay_rtol)
            or replay_atol < 0
            or replay_rtol < 0
        ):
            raise ValueError("Replay tolerances must be finite and nonnegative")
        self.replay_atol = replay_atol
        self.replay_rtol = replay_rtol

    def backward(
        self,
        microbatches: Iterable[Any],
        *,
        forward: Forward,
        pool_loss: PoolLoss,
    ) -> StepReport:
        """Run two passes and accumulate gradients; return the true scalar loss."""
        if not torch.is_grad_enabled():
            raise RuntimeError("backward must be called with autograd enabled")
        batches, device = self._collect(microbatches, forward)
        end_rng = RNGState.capture()
        try:
            leaf = torch.cat([batch.margins for batch in batches]).to(device).requires_grad_(True)
            pool = pool_loss(leaf)
            if not isinstance(pool, Tensor) or pool.ndim != 0:
                raise ValueError("pool_loss must return a scalar Tensor")
            if not bool(torch.isfinite(pool)):
                raise FloatingPointError("pool_loss produced a non-finite objective")
            if not end_rng.agrees_with(RNGState.capture()):
                raise RuntimeError("pool_loss must not consume random numbers")
            if not pool.requires_grad:
                raise ValueError("pool_loss must remain differentiable in its margin argument")
            coefficients = torch.autograd.grad(pool, leaf)[0].detach()
            if not bool(torch.isfinite(coefficients).all()):
                raise FloatingPointError("pool_loss produced non-finite margin gradients")
            pool_value = float(pool.detach())
            del pool, leaf
            local_value = self._replay(batches, coefficients, forward, device)
        finally:
            # Match the RNG position after one complete set of forward calls.
            end_rng.restore()
        return StepReport(
            loss=local_value + pool_value,
            local_loss=local_value,
            pool_loss=pool_value,
            microbatches=len(batches),
            margins=sum(batch.margins.numel() for batch in batches),
        )

    @staticmethod
    def _collect(
        microbatches: Iterable[Any], forward: Forward
    ) -> tuple[list[_ReplayBatch], torch.device]:
        batches: list[_ReplayBatch] = []
        device = None
        with torch.no_grad():
            for value in microbatches:
                rng = RNGState.capture()
                margins, local_loss = _check_terms(forward(value))
                if device is not None and margins.device != device:
                    raise ValueError("All microbatches must return margins on one device")
                device = margins.device
                if device.type == "cuda" and not rng.cuda:
                    raise RuntimeError("Initialize the CUDA model before collecting a step")
                if device.type not in {"cpu", "cuda"}:
                    raise ValueError("Replay currently supports only CPU and CUDA devices")
                batches.append(
                    _ReplayBatch(
                        value=value,
                        rng=rng,
                        margins=margins.detach().cpu().clone(),
                        local_loss=float(local_loss),
                    )
                )
                del margins, local_loss
        if not batches or device is None:
            raise ValueError("A two-pass step requires at least one microbatch")
        return batches, device

    def _replay(
        self,
        batches: list[_ReplayBatch],
        coefficients: Tensor,
        forward: Forward,
        device: torch.device,
    ) -> float:
        cursor = 0
        total_local = 0.0
        for index, batch in enumerate(batches):
            batch.rng.restore()
            margins, local_loss = _check_terms(forward(batch.value))
            if margins.device != device or margins.shape != batch.margins.shape:
                raise RuntimeError(f"Replay shape or device changed in microbatch {index}")
            expected = batch.margins.to(device)
            if not torch.allclose(
                margins.detach(), expected, atol=self.replay_atol, rtol=self.replay_rtol
            ) or not math.isclose(
                float(local_loss.detach()),
                batch.local_loss,
                abs_tol=self.replay_atol,
                rel_tol=self.replay_rtol,
            ):
                raise RuntimeError(
                    f"Replay values changed in microbatch {index}; discard partial gradients"
                )
            count = margins.numel()
            surrogate = local_loss + torch.dot(coefficients[cursor : cursor + count], margins)
            surrogate.backward()
            total_local += float(local_loss.detach())
            cursor += count
            del margins, local_loss, expected, surrogate
        return total_local
