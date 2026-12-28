"""Pruning by magnitude: the zeros that were asked for, and they stay."""

from pathlib import Path

import pytest

from edgeforge.contracts.arrays import Json
from edgeforge.contracts.artifact import Checkpoint
from edgeforge.contracts.compression import TransformRequest
from edgeforge.contracts.precision import DType
from edgeforge.contracts.training import Budget
from edgeforge.registry import family, transform
from edgeforge.store import weights

BUDGET = Budget(steps=3, batch_size=8, learning_rate=0.01, autocast=DType.FP32)


def test_the_zeros_survive_the_training(untrained: Checkpoint, tmp_path: Path) -> None:
    synthetic = family("synthetic")
    request = TransformRequest(synthetic, untrained, {"zeros": 0.75}, BUDGET, None, 0, "cpu", tmp_path / "pruned")
    result = transform("magnitude").apply(request)
    pruned, source = (weights.restore(synthetic, item) for item in (result.variant, untrained))
    for (name, weight), before in zip(pruned.named_parameters(), source.parameters(), strict=True):
        if weight.ndim > 1:
            assert int((weight == 0).sum()) == 0.75 * weight.numel(), name
            gone = before.abs()[weight == 0].max()
            assert gone <= before.abs()[weight != 0].min(), name
    assert result.control is not None
    assert (result.control.start, result.control.budget) == (untrained, BUDGET)


@pytest.mark.parametrize(
    "parameters", [{}, {"zeros": 0.0}, {"zeros": 1.0}, {"zeros": "80%"}, {"zeros": 0.8, "ones": 1}]
)
def test_it_refuses_what_it_does_not_understand(parameters: dict[str, Json]) -> None:
    info = family("synthetic").info
    assert transform("magnitude").refuses(info, {"zeros": 0.8}) is None
    assert transform("magnitude").refuses(info, parameters)
