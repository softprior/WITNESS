"""Small value types for a training step; no model framework dependency."""

from dataclasses import dataclass


@dataclass(frozen=True)
class StepReport:
    """The true objective, never the value of the gradient surrogate.

    Loss values are detached Python floats. ``margins`` counts the scalar inputs
    to the pool, and ``microbatches`` counts calls in each forward pass.
    """

    loss: float
    local_loss: float
    pool_loss: float
    microbatches: int
    margins: int
