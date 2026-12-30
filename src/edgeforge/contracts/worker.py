"""One process per cell. It reads one JSON request per line and answers with one line.

Each operation is a module in `edgeforge/worker/operations/` that defines a dataclass
`Arguments` and `run(cell: OpenCell, arguments: Arguments) -> <dataclass>`.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from edgeforge.contracts.arrays import Json
from edgeforge.contracts.artifact import Artifact
from edgeforge.contracts.engine import CellSpec, EngineInfo, Session
from edgeforge.contracts.family import ModelFamily
from edgeforge.contracts.measurement import LoadTimes, MemoryUse


@dataclass(frozen=True, slots=True)
class WorkerRequest:
    operation: str  # "prepare", "open", "close" or the name of a module: "fidelity", "evaluate", "burst", "generate"...
    arguments: Mapping[str, Json]


@dataclass(frozen=True, slots=True)
class WorkerFailure:
    kind: str  # name of the exception
    message: str


@dataclass(frozen=True, slots=True)
class WorkerReply:
    result: Json = None
    failure: WorkerFailure | None = None


@dataclass(frozen=True, slots=True)
class Opened:
    """The answer to "open": what loading cost, measured inside the new process."""

    engine: EngineInfo
    load: LoadTimes
    memory: MemoryUse


@dataclass(frozen=True, slots=True, eq=False)
class OpenCell:
    """What an operation receives."""

    spec: CellSpec
    family: ModelFamily
    artifact: Artifact
    session: Session
    opened: Opened
