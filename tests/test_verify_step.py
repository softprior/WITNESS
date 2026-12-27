"""Check the single-step comparison and its device contract without a GPU."""

import pytest
import torch

from recipes.verify_step import run


def test_cpu_step_matches_retained_graph_and_preserves_rng():
    state = torch.get_rng_state()
    result = run("cpu")
    assert torch.equal(torch.get_rng_state(), state)
    assert result["device"] == "cpu"
    assert result["microbatches"] == 2
    assert result["margins"] == 6
    assert result["rng_match"]
    assert result["margin_max_abs_error"] == 0
    assert result["loss_abs_error"] < 1e-6
    assert result["gradient_max_abs_error"] < 1e-6
    assert result["parameter_max_abs_error"] < 1e-6


def test_cuda_request_cannot_fall_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        run("cuda:0")
