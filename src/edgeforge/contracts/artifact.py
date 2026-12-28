"""What the compression side leaves on disk and the engines read."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields
from enum import StrEnum
from pathlib import Path, PurePosixPath

from edgeforge.contracts.arrays import Json
from edgeforge.contracts.precision import Precision


class ModelIdentity(StrEnum):
    """The line drawn by the closed division of MLPerf: calibrating keeps the model, retraining does not."""

    SAME = "same_model"
    DIFFERENT = "different_model"


class LayerKind(StrEnum):
    CONV = "conv"
    LINEAR = "linear"
    EMBEDDING = "embedding"
    MATMUL = "matmul"  # product of two activations, without weights


@dataclass(frozen=True, slots=True)
class TensorSpec:
    name: str
    dtype: str  # NumPy name
    shape: tuple[int | str, ...]  # a string names an axis that can change: "batch", "length"


@dataclass(frozen=True, slots=True)
class LayerInfo:
    """One layer, named after its PyTorch module (`blocks.0.attn.q_proj`) everywhere."""

    name: str
    kind: LayerKind
    weight: str | None  # name of the tensor in the file
    activation: str | None
    output: str
    weight_shape: tuple[int, ...]
    channel_axis: int | None
    macs: int  # multiplications for one example
    nonzero: int  # weights that are not zero


@dataclass(frozen=True, slots=True)
class GraphInfo:
    file: str
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    carry: Mapping[str, str] = field(default_factory=dict[str, str])  # output -> input of the next step
    domains: tuple[str, ...] = ()  # non-standard ONNX operator sets that it needs: "com.microsoft", "edgeforge"


def inside(path: str) -> str:
    """Give back a path that stays in the folder that holds it, and refuse any other."""
    parts = PurePosixPath(path).parts
    if not parts or parts[0] == "/" or ".." in parts:
        raise ValueError(f"'{path}' leaves its folder")
    return path


@dataclass(frozen=True, slots=True)
class FileRecord:
    path: str  # relative to the folder that holds it
    size: int
    sha256: str

    def __post_init__(self) -> None:
        inside(self.path)


@dataclass(frozen=True, slots=True)
class Provenance:
    """Enough to repeat a result. Paths are relative and the host name is never stored."""

    command: tuple[str, ...]
    commit: str
    dirty: bool
    config_sha256: str
    seeds: tuple[int, ...]
    data: Mapping[str, str]  # data set -> sha256
    parents: tuple[str, ...]  # sha256 of the checkpoints or artifacts it comes from
    versions: Mapping[str, str]
    hardware: Mapping[str, str]
    started_at: str  # ISO 8601, UTC
    duration_s: float


@dataclass(frozen=True, slots=True)
class Step:
    """A component by name, with its own parameters."""

    name: str
    parameters: Mapping[str, Json] = field(default_factory=dict[str, Json])


def _digest(item: "Checkpoint | Artifact") -> str:
    """Hash everything that says what the item is, and not when, where or under which name it was made.

    The folder in the store is called like this, so nobody can touch a file, or the manifest that says which
    layers were left out or whether the model was retrained, without breaking the name.
    """
    told = {f.name: getattr(item, f.name) for f in fields(item) if f.name not in ("root", "provenance", "variant")}
    told["files"] = sorted(item.files, key=lambda file: file.path)
    return hashlib.sha256(json.dumps(told, sort_keys=True, default=asdict).encode()).hexdigest()


@dataclass(frozen=True, slots=True)
class Checkpoint:
    """PyTorch weights in safetensors plus the steps that rebuild the module before loading them."""

    family: str
    preset: str
    identity: ModelIdentity
    root: Path  # set when the folder is opened; written as "."
    files: tuple[FileRecord, ...]
    transforms: tuple[Step, ...]
    provenance: Provenance

    @property
    def sha256(self) -> str:
        return _digest(self)


@dataclass(frozen=True, slots=True)
class Artifact:
    """A model that some engine reads, with the account of what was and was not quantized.

    Besides the model, `files` holds two optional archives read with `allow_pickle=False`:
    `quantization.npz` (the QuantParams of every tensor) and `reference.npz` (sixteen
    inputs and what this same checkpoint answers in floating point). The second one is what
    fidelity is measured against, so a pruned model is never compared with the unpruned one.

    `declared` is what the engine is asked to do with the file, so it belongs to the identity:
    the same FP32 file declared FP32 and BF16 makes two artifacts, and OpenVINO runs both.
    """

    variant: str
    family: str
    format: str  # "onnx", "torch", "trt_engine": each engine lists the ones it reads
    identity: ModelIdentity
    root: Path  # set when the folder is opened; written as "."
    model_files: tuple[str, ...]  # the ones that count for the published size
    files: tuple[FileRecord, ...]
    graphs: Mapping[str, GraphInfo]  # always "main"; "decode" too when the model writes word by word
    declared: Precision  # the engine sets itself up from here and then tells what it really did
    layers: tuple[LayerInfo, ...]
    quantized: tuple[str, ...]
    skipped: Mapping[str, str]  # layer -> reason
    portable: bool  # False if it depends on the GPU, the driver or the instruction set
    provenance: Provenance

    def __post_init__(self) -> None:
        opened = {*self.model_files, *(graph.file for graph in self.graphs.values())}
        if loose := sorted(opened - {file.path for file in self.files}):
            raise ValueError(f"there is no hash for {', '.join(loose)}")

    @property
    def sha256(self) -> str:
        return _digest(self)

    @property
    def size_bytes(self) -> int:
        return sum(f.size for f in self.files if f.path in self.model_files)

    @property
    def macs(self) -> int:
        return sum(layer.macs for layer in self.layers)
