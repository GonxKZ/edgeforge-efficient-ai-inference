"""The two kinds of optimization: one changes the weights, the other writes the file an engine reads."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from edgeforge.contracts.arrays import Json
from edgeforge.contracts.artifact import Artifact, Checkpoint, ModelIdentity
from edgeforge.contracts.family import FamilyInfo, ModelFamily
from edgeforge.contracts.precision import Precision
from edgeforge.contracts.training import Budget, TrainingRecord
from edgeforge.contracts.variant import CalibrationSpec

if TYPE_CHECKING:
    from torch import nn


@dataclass(frozen=True, slots=True)
class TransformRequest:
    family: ModelFamily
    source: Checkpoint
    parameters: Mapping[str, Json]
    budget: Budget  # the one of the preset, with the changes of the "budget" parameter of the step
    calibration: CalibrationSpec | None  # the one of the variant, only for a technique that says `calibrates`
    seed: int
    device: str
    workdir: Path


@dataclass(frozen=True, slots=True)
class Control:
    """What the runner trains next to a technique: the same data in the same order, without the technique.

    The start is the source, or the new network when the technique makes one (a student, a small network
    from scratch). With zero steps the start is already the control: that is the case of a technique that
    never sees a label and only imitates its source.
    """

    start: Checkpoint
    budget: Budget


@dataclass(frozen=True, slots=True)
class TransformResult:
    variant: Checkpoint
    record: TrainingRecord | None = None  # None if nothing was trained
    control: Control | None = None

    def __post_init__(self) -> None:
        if (self.record is None) != (self.control is None):
            raise ValueError("a technique that trains says what its control is, and the others have none")


class Transform(Protocol):
    """Checkpoint in, checkpoint out: QAT, GPTQ, AWQ, pruning, distillation, low rank, LoRA."""

    @property
    def identity(self) -> ModelIdentity: ...

    @property
    def calibrates(self) -> bool:
        """Say if it looks at calibration data. If not, the same training serves variants that calibrate differently."""
        ...

    def refuses(self, family: FamilyInfo, parameters: Mapping[str, Json]) -> str | None:
        """Return why these parameters make no sense for that family, or None."""
        ...

    def apply(self, request: TransformRequest) -> TransformResult: ...

    def rebuild(self, module: "nn.Module", parameters: Mapping[str, Json]) -> "nn.Module":
        """Give a fresh module the shape this technique left, before the weights are loaded."""
        ...


@dataclass(frozen=True, slots=True)
class RecipeRequest:
    variant: str
    family: ModelFamily
    checkpoint: Checkpoint
    precision: Precision
    calibration: CalibrationSpec | None
    exceptions: Mapping[str, Precision]
    parameters: Mapping[str, Json]
    workdir: Path
    base: Artifact | None = None  # the same checkpoint in FP32, so that it is exported only once


class Recipe(Protocol):
    """Checkpoint in, engine file out. Never trains."""

    @property
    def format(self) -> str: ...

    def refuses(self, family: FamilyInfo, precision: Precision) -> str | None:
        """Return why this recipe cannot give that precision to that family, or None."""
        ...

    def build(self, request: RecipeRequest) -> Artifact: ...
