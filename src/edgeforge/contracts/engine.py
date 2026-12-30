"""Four verbs for every engine, and an account of what the engine really did."""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from edgeforge.contracts.arrays import Json, TensorMap
from edgeforge.contracts.artifact import Artifact, Provenance
from edgeforge.contracts.precision import DType, Precision
from edgeforge.contracts.variant import Device, DeviceKind, EngineSpec


class Outcome(StrEnum):
    NATIVE = "native"  # the heavy operators computed in the requested type
    PARTIAL = "partial"
    CONVERTED = "converted"  # the engine computed in another type and said nothing
    REJECTED = "rejected"  # it does not load or compile, with a message
    CRASHED = "crashed"
    WRONG = "wrong"  # it runs and does not answer what the file says
    UNVERIFIED = "unverified"  # it runs and the engine does not tell the type
    UNTESTED = "untested"
    SIMULATED = "simulated"  # PyTorch imitates the arithmetic: it says something about quality, nothing about speed


@dataclass(frozen=True, slots=True)
class OperatorRun:
    name: str
    kind: Literal["conv", "matmul", "attention", "convert", "other"]  # the first three are the heavy ones
    kernel: str
    provider: str
    compute: str  # DType value of the kernel that ran, not of the tensor that enters
    weights: str | None
    time_ns: int | None


@dataclass(frozen=True, slots=True)
class ExecutionReport:
    """Read from the logs of the engine after running, never from what was asked."""

    requested: Precision
    operators: tuple[OperatorRun, ...]
    providers: tuple[str, ...]
    effective_options: Mapping[str, Json]
    warnings: tuple[str, ...]
    libraries: Mapping[str, str]

    def share(self, dtype: DType, *, of: Literal["compute", "weights"] = "compute", left_out: int = 0) -> float | None:
        """Return the fraction of heavy operators in that type, or None if the engine showed none.

        `left_out` is how many products the file itself keeps in floating point, such as those of
        the attention: running them in another type is what was asked, so they are not counted.
        """
        heavy = [op for op in self.operators if op.kind in ("conv", "matmul", "attention")]
        found = [op.compute if of == "compute" else op.weights for op in heavy]
        asked = found.count(dtype.value)
        total = asked + max(0, len(found) - asked - left_out)
        return None if not found else asked / total if total else 0.0


@dataclass(frozen=True, slots=True)
class EngineInfo:
    name: str
    versions: Mapping[str, str]
    licenses: Mapping[str, str]
    reads: tuple[str, ...]  # values of Artifact.format
    devices: tuple[DeviceKind, ...]
    options: Mapping[str, Json]
    telemetry: Literal["none", "disabled", "unknown"]


class Session(Protocol):
    """Used by one thread at a time."""

    def run(self, inputs: TensorMap) -> TensorMap:
        """Go from CPU memory to CPU memory, copies included."""
        ...

    def sibling(self) -> "Session":
        """Return another session over the same loaded weights, for another client."""
        ...

    def report(self) -> ExecutionReport:
        """Only for sessions opened with trace=True; the others raise TraceDisabled."""
        ...

    def close(self) -> None: ...


@runtime_checkable
class DeviceSession(Session, Protocol):
    """For engines that can leave tensors on the device between runs."""

    def bind(self, inputs: TensorMap, carry: Mapping[str, str]) -> None:
        """Copy the inputs once. `carry` says which output becomes which input of the next step."""
        ...

    def step(self, inputs: TensorMap) -> None: ...

    def fetch(self, names: Sequence[str]) -> TensorMap: ...


class Engine(Protocol):
    """Built by its plugin with its own options already validated."""

    @property
    def info(self) -> EngineInfo: ...

    def refuses(self, artifact: Artifact, device: Device, *, graph: str = "main") -> str | None:
        """Return why this engine cannot do there what the file declares, or None. Must not open the file."""
        ...

    def prepare(self, artifact: Artifact, device: Device, workdir: Path) -> Artifact:
        """Compile for this machine the graphs that it does not refuse, and return the artifact that `load` opens.

        Only for engines whose card says `compiles`; the others return what they are given. It runs
        in its own process, and the store keeps the result under a key that holds `info`, so the
        versions, the card and the driver must be there. The new artifact keeps `reference.npz`,
        because fidelity is measured on the file that is loaded.
        """
        ...

    def load(self, artifact: Artifact, device: Device, *, graph: str = "main", trace: bool = False) -> Session:
        """With trace=True the session tells what it ran. It is never timed: profiling changes the times."""
        ...


class EngineError(Exception):
    """Base of the errors that an engine can hand back to the comparison."""


class TraceDisabled(EngineError):
    """The account was asked of a session opened for the clock."""


class ProviderFallback(EngineError):
    """The engine moved the work to another device."""


class LayersSkipped(EngineError):
    """The file has layers left in floating point that nobody declared."""


class NotFinite(EngineError):
    """The engine answers with infinity, or with something that is not a number."""


@dataclass(frozen=True, slots=True)
class CellSpec:
    """One file in one engine on one device: what a worker process opens."""

    variant: str
    family: str
    artifact: str  # sha256 in the store; empty if it could not be built
    target: EngineSpec
    graph: str = "main"
    batch: int = 1
    length: int | None = None
    seed: int = 0  # of the experiment: weights, calibration draw and inputs of the clock

    @property
    def key(self) -> str:
        """Short name, unique inside an experiment, for file names and rows."""
        engine, device, name = self.target.engine, self.target.device, self.target.name
        rest = json.dumps([dict(engine.parameters), name], sort_keys=True)
        mark = "~" + hashlib.sha256(rest.encode()).hexdigest()[:6] if engine.parameters or name else ""
        length = "" if self.length is None else f"-l{self.length}"
        graph = "" if self.graph == "main" else f"-{self.graph}"
        place = f"{engine.name}{mark}-{device.kind}{device.index}-t{device.threads}"
        return f"{self.variant}-s{self.seed}-{place}-b{self.batch}{length}{graph}"


EXACT = 999.0  # decibels between two equal answers: JSON has no infinity


@dataclass(frozen=True, slots=True)
class Fidelity:
    """Distance to the two answers that `reference.npz` holds for the same checkpoint.

    The one in floating point says what quantizing costs. The one imitated with the scales of the file
    says whether the engine is right: SmolLM2 with INT4 weights stays at 10 dB of its floating-point
    answer in an engine that works, the same as in FP16 in an engine that overflows.
    """

    sqnr_db: float  # to the answer in floating point; EXACT if it is the same
    max_abs: float
    agreement: float  # share of equal top answers
    expected_db: float | None = None  # to the imitated answer; None if nothing is quantized


@dataclass(frozen=True, slots=True)
class CellRecord:
    """One row of the compatibility table."""

    cell: CellSpec
    requested: Precision
    outcome: Outcome
    compute_share: Mapping[str, float]
    weight_share: Mapping[str, float]
    kernels: Mapping[str, int]
    inserted_conversions: int
    fidelity: Fidelity | None
    error: str | None
    engine: EngineInfo
    provenance: Provenance


def classify(report: ExecutionReport, fidelity: Fidelity, *, minimum_sqnr_db: float, left_out: int = 0) -> Outcome:
    """Fidelity goes first: a wrong answer is wrong whatever type computed it."""
    found = fidelity.sqnr_db if fidelity.expected_db is None else fidelity.expected_db
    if not found >= minimum_sqnr_db:  # also catches NaN
        return Outcome.WRONG
    share = report.share(report.requested.compute, left_out=left_out)
    if share is None:
        return Outcome.UNVERIFIED
    if share >= 0.95:
        return Outcome.NATIVE
    return Outcome.PARTIAL if share >= 0.05 else Outcome.CONVERTED
