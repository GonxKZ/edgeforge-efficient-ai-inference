"""The imitated arithmetic, and the gradient that goes through it."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from edgeforge.contracts.precision import DType, QuantParams
from edgeforge.quantize.params import affine, dequantize, quantize, symmetric
from edgeforge.quantize.simulate import fake_quantize, simulate


def test_it_gives_the_numbers_of_the_file() -> None:
    values = np.random.default_rng(0).normal(0, 1, (4, 9)).astype(np.float32)
    for params in (affine(-2.0, 2.5), symmetric(values, axis=0), symmetric(values, bits=4)):
        imitated = fake_quantize(torch.from_numpy(values), params, axis=0).numpy()
        np.testing.assert_allclose(imitated, dequantize(quantize(values, params), params), rtol=1e-6)


@pytest.mark.parametrize("params", [symmetric(127), affine(-127, 128)], ids=["weights", "inputs"])
def test_a_half_goes_to_the_even_number_as_in_the_file(params: QuantParams) -> None:
    halves, even = np.arange(-2.5, 3, dtype=np.float32), [-2, -2, 0, 0, 2, 2]
    assert params.scale == 1
    assert fake_quantize(torch.from_numpy(halves), params).tolist() == even
    assert dequantize(quantize(halves, params), params).tolist() == even


def test_the_gradient_passes_inside_the_range_and_stops_outside() -> None:
    value = torch.tensor([-9.0, -0.3, 0.2, 0.9, 9.0], requires_grad=True)
    fake_quantize(value, affine(-1.0, 1.0)).sum().backward()
    assert value.grad is not None
    assert value.grad.tolist() == [0, 1, 1, 1, 0]


def test_only_the_layers_with_scales_change() -> None:
    torch.manual_seed(0)
    module = nn.Sequential(nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 3))
    before = [weight.detach().clone() for weight in module.parameters()]
    first = module.get_parameter("0.weight").detach().numpy()
    simulate(module, {"0.weight": symmetric(first, axis=0), "0.input": affine(-1, 1)})
    after = list(module.parameters())
    assert not torch.equal(after[0], before[0])
    assert all(torch.equal(a, b) for a, b in zip(after[1:], before[1:], strict=True))
    assert not torch.equal(module(torch.full((1, 6), 0.7)), module(torch.full((1, 6), 0.69)))
    assert torch.equal(module(torch.full((1, 6), 5.0)), module(torch.full((1, 6), 1.1)))  # it saturates


def test_it_does_not_pretend_to_imitate_what_it_does_not() -> None:
    scales = {"0.weight": symmetric(np.ones((1, 1)))}
    with pytest.raises(ValueError, match="not imitated"):
        simulate(nn.Sequential(nn.Linear(1, 1)), scales, DType.FP16)
    with pytest.raises(ValueError, match="not imitated"):
        simulate(nn.Sequential(nn.Linear(1, 1)), {"0.input": replace(affine(0, 1), dynamic=True)})
