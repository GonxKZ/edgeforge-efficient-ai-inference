"""The arithmetic of a quantized file, imitated in PyTorch: same scales, same rounding, floating point underneath.

It is how quality is measured on the GPU, how QAT trains, and the only way to look at INT4 in
convolutions, which no engine runs. A result measured with it is called simulated.
"""

from collections.abc import Callable

import torch
from torch import Tensor, nn

from edgeforge.contracts.precision import DType, QuantParams
from edgeforge.quantize.params import LayerParams


class _Rounded(torch.autograd.Function):
    """Round half to even; the gradient passes as if nothing had happened (straight-through estimator)."""

    @staticmethod
    def forward(ctx: object, value: Tensor) -> Tensor:
        return torch.round(value)

    @staticmethod
    def backward(ctx: object, *grads: Tensor) -> Tensor:
        return grads[0]


def fake_quantize(value: Tensor, params: QuantParams, *, axis: int | None = None) -> Tensor:
    """Send `value` to the grid of `params` and back. Outside the range the gradient is zero."""
    shape = [-1 if i == axis else 1 for i in range(value.ndim)] if params.axis is not None else []
    scale = torch.as_tensor(params.scale, dtype=value.dtype, device=value.device).reshape(shape)
    zero = torch.as_tensor(params.zero_point, dtype=value.dtype, device=value.device).reshape(shape)
    rounded: Callable[[Tensor], Tensor] = _Rounded.apply
    level = torch.clamp(rounded(value / scale) + zero, params.qmin, params.qmax)
    return (level - zero) * scale


def simulate(module: nn.Module, params: LayerParams, compute: DType = DType.FP32) -> nn.Module:
    """Replace the weights and quantize the inputs of the layers that have parameters. Changes `module` in place."""
    if compute in (DType.FP16, DType.BF16) or any(p.dynamic for p in params.values()):
        raise ValueError("arithmetic in half precision and ranges found while running are not imitated")
    layers = {key.removesuffix(".weight") for key in params if key.endswith(".weight")}
    for name in layers:
        layer = module.get_submodule(name)
        weight = layer.get_parameter("weight")
        with torch.no_grad():
            weight.copy_(fake_quantize(weight, params[f"{name}.weight"], axis=0))  # output channels, in PyTorch
        entering = params.get(f"{name}.input")
        if entering is not None:
            layer.register_forward_pre_hook(_quantized_input(entering))
    return module


def _quantized_input(params: QuantParams) -> Callable[[nn.Module, tuple[Tensor, ...]], tuple[Tensor, ...]]:
    def hook(_layer: nn.Module, inputs: tuple[Tensor, ...]) -> tuple[Tensor, ...]:
        return (fake_quantize(inputs[0], params), *inputs[1:])

    return hook
