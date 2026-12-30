"""Which number format is stored, which one computes, and how a scale is shared."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Literal

import numpy as np
from numpy.typing import NDArray


class DType(StrEnum):
    FP32 = "fp32"
    TF32 = "tf32"  # FP32 storage, 10-bit mantissa: three GPU engines turn it on by themselves
    FP16 = "fp16"
    BF16 = "bf16"
    FP8 = "fp8_e4m3"
    INT8 = "int8"
    INT4 = "int4"


class Activations(StrEnum):
    FLOAT = "float"
    STATIC = "static"
    DYNAMIC = "dynamic"


@dataclass(frozen=True, slots=True)
class Granularity:
    kind: Literal["tensor", "channel", "block"] = "tensor"
    block: int | None = None

    def __post_init__(self) -> None:
        if (self.kind == "block") != (self.block is not None):
            raise ValueError("a block size goes with the 'block' granularity and with no other")


@dataclass(frozen=True, slots=True)
class Precision:
    """What is asked for. Storage and arithmetic go apart: INT4 is almost always storage only."""

    weights: DType = DType.FP32
    compute: DType = DType.FP32
    activations: Activations = Activations.FLOAT
    granularity: Granularity = field(default_factory=Granularity)  # of the weights
    symmetric: bool = True  # of the weights; each recipe says which activations its engine wants


@dataclass(frozen=True, slots=True, eq=False)
class QuantParams:
    """The scale of one tensor: `stored = cast(round(real / scale) + zero_point)` in every library.

    ONNX Runtime divides by 127, TorchAO by 127.5 and NVIDIA keeps the inverse, so the
    numbers travel with the model instead of a label such as "symmetric int8".

    A dynamic range covers the whole tensor (`axis=None`), each vector of the last axis
    (`axis=-1`) or each group of `block` values of it: the difference decides whether a
    language model survives.
    """

    stored: Literal["int8", "uint8", "int4", "uint4", "fp8_e4m3"]
    qmin: int
    qmax: int
    scale: NDArray[np.float32]  # 0-d per tensor, 1-d per channel, 2-d per channel and block
    zero_point: NDArray[np.int32]
    axis: int | None = None
    block: int | None = None
    dynamic: bool = False  # the engine finds the range while it runs, and `scale` is empty
    criterion: str = "max"
    calibration_sha256: str | None = None
    rounding: Literal["half_even"] = "half_even"
