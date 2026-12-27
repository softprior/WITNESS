"""Capture the Torch generators used by a deterministic replay."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class RNGState:
    cpu: Tensor
    cuda: tuple[Tensor, ...]

    @classmethod
    def capture(cls) -> "RNGState":
        # A loaded CUDA model initializes the generators before this entry point.
        # CPU-only use does not initialize a CUDA context.
        cuda = ()
        if torch.cuda.is_initialized():
            cuda = tuple(state.clone() for state in torch.cuda.get_rng_state_all())
        return cls(torch.get_rng_state().clone(), cuda)

    def restore(self) -> None:
        torch.set_rng_state(self.cpu)
        if self.cuda:
            torch.cuda.set_rng_state_all(list(self.cuda))

    def agrees_with(self, other: "RNGState") -> bool:
        return (
            torch.equal(self.cpu, other.cpu)
            and len(self.cuda) == len(other.cuda)
            and all(torch.equal(a, b) for a, b in zip(self.cuda, other.cuda, strict=True))
        )
