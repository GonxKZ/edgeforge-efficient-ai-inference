"""Scales and zero points, with the same rounding as ONNX QuantizeLinear: half to even.

Parameters travel in a dictionary whose keys name the PyTorch layer, never the tensor of one file:
`<layer>.weight`, `<layer>.input` and `<layer>.output`. Calibration, QAT, the simulator and the
ONNX writer read the same dictionary; a layer without a key stays in floating point.
"""

import json
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from edgeforge.contracts.precision import QuantParams

type LayerParams = Mapping[str, QuantParams]

RANGES = {"int8": (-127, 127), "uint8": (0, 255), "int4": (-7, 7)}


def _step(reach: ArrayLike, steps: int) -> NDArray[np.float32]:
    """Split a range in steps. One that is null, or so small that FP32 would make its step zero, gets any other."""
    step = np.asarray(reach, np.float64) / steps
    return np.where(step >= np.finfo(np.float32).tiny, step, 1.0).astype(np.float32)


def symmetric(values: ArrayLike, *, bits: int = 8, axis: int | None = None) -> QuantParams:
    """Zero stays at zero; one scale for the whole tensor or one for each index of `axis`."""
    real = np.asarray(values, np.float32)
    stored = "int8" if bits == 8 else "int4"
    low, high = RANGES[stored]
    others = None if axis is None else tuple(i for i in range(real.ndim) if i != axis)
    scale = _step(np.abs(real).max(axis=others), high)
    return QuantParams(stored, low, high, scale, np.zeros_like(scale, np.int32), axis)


def symmetric_range(low: float, high: float) -> QuantParams:
    """Signed activations, the only ones that TensorRT takes."""
    return symmetric(np.array([low, high]))


def affine(low: float, high: float) -> QuantParams:
    """Unsigned activations. The real zero must be representable: padding is made of zeros."""
    low, high = min(low, 0.0), max(high, 0.0)
    qmin, qmax = RANGES["uint8"]
    scale = _step(high - low, qmax - qmin)
    zero = np.clip(np.rint(qmin - low / scale), qmin, qmax).astype(np.int32)
    return QuantParams("uint8", qmin, qmax, scale, zero)


def _aligned[T: np.generic](part: NDArray[T], like: NDArray[np.generic], axis: int | None) -> NDArray[T]:
    return part if axis is None else part.reshape([-1 if i == axis else 1 for i in range(like.ndim)])


def quantize(values: ArrayLike, params: QuantParams) -> NDArray[np.int32]:
    real = np.asarray(values, np.float32)
    level = np.rint(real / _aligned(params.scale, real, params.axis)) + _aligned(params.zero_point, real, params.axis)
    return np.clip(level, params.qmin, params.qmax).astype(np.int32)


def dequantize(levels: NDArray[np.int32], params: QuantParams) -> NDArray[np.float32]:
    centred = levels - _aligned(params.zero_point, levels, params.axis)
    return (centred * _aligned(params.scale, levels, params.axis)).astype(np.float32)


def save_params(path: Path, params: LayerParams) -> None:
    arrays: dict[str, NDArray[np.generic]] = {}
    for name, p in params.items():
        rest = {k: v for k, v in asdict(p).items() if k not in ("scale", "zero_point")}
        arrays |= {f"{name}|scale": p.scale, f"{name}|zero_point": p.zero_point}
        arrays[f"{name}|rest"] = np.array(json.dumps(rest), dtype=np.str_)
    np.savez(path, allow_pickle=False, **arrays)


def load_params(path: Path) -> dict[str, QuantParams]:
    with np.load(path, allow_pickle=False) as stored:
        names = [key.removesuffix("|rest") for key in stored if key.endswith("|rest")]
        return {
            n: QuantParams(
                scale=stored[f"{n}|scale"], zero_point=stored[f"{n}|zero_point"], **json.loads(str(stored[f"{n}|rest"]))
            )
            for n in names
        }
