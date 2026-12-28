"""A model with its data and its quality measures, in two halves: only the second one loads PyTorch."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
from numpy.typing import NDArray

from edgeforge.contracts.arrays import Predictor, TensorMap
from edgeforge.contracts.artifact import Checkpoint, TensorSpec
from edgeforge.contracts.engine import Session
from edgeforge.contracts.precision import DType
from edgeforge.contracts.quality import HoldoutPermit, QualityTable, Split, SuiteSpec
from edgeforge.contracts.training import Budget, TorchBatch
from edgeforge.contracts.variant import CalibrationSpec

if TYPE_CHECKING:
    import torch
    from torch import nn


@dataclass(frozen=True, slots=True)
class FamilyInfo:
    name: str
    task: str
    presets: Mapping[str, str]  # name -> one line that describes it; the contract tests use the first: a small one
    suites: tuple[SuiteSpec, ...]
    datasets: tuple[str, ...]  # names in the `datasets.toml` of the family
    published_dtype: DType  # sizes are compared from this one: BF16 for the language model
    lengths: tuple[int, ...]  # input lengths of the measurement plan; empty if fixed


@dataclass(frozen=True, slots=True, eq=False)
class CalibrationSet:
    spec: CalibrationSpec
    indices: NDArray[np.int64]  # positions in the training split
    batches: tuple[TensorMap, ...]
    sha256: str


class ModelFamily(Protocol):
    """What the process that runs an engine needs. Adding a model means adding a folder that implements this."""

    @property
    def info(self) -> FamilyInfo: ...

    def inputs(self, *, graph: str = "main", batch: int, length: int | None, seed: int) -> TensorMap:
        """Return realistic inputs of one graph for the clock. Their content never feeds a quality number."""
        ...

    def whole(self, graph: str, session: Session) -> Predictor:
        """Make the session of any graph answer like the one of `main`: a single reference judges them all.

        A graph with a cache starts with it empty, takes half of the words at once and the rest one by one.
        """
        ...

    def calibration(self, spec: CalibrationSpec, *, batch_size: int) -> CalibrationSet:
        """Draw calibration examples from the training split and from nowhere else."""
        ...

    def evaluate(
        self,
        suite: str,
        predict: Predictor,
        split: Split,
        *,
        batch_size: int,
        limit: int | None = None,
        reference: Predictor | None = None,
        permit: HoldoutPermit | None = None,
    ) -> QualityTable:
        """Score any engine. With `reference`, also fill the columns that compare whole distributions.

        `limit` keeps that many examples of the suite, always the same ones and spread over its groups.
        """
        ...

    def baselines(self, suite: str, split: Split, *, permit: HoldoutPermit | None = None) -> Mapping[str, QualityTable]:
        """Score the simple methods that a published model has to beat."""
        ...

    def write_sample(self, data: Path) -> None:
        """Write a tiny made-up copy of the raw data, so that tests run the real code without downloads."""
        ...

    def network(self) -> "Network":
        """Import PyTorch and return the half that needs it."""
        ...


@dataclass(frozen=True, slots=True, eq=False)
class GraphSource:
    """One graph to export: "main", and "decode" with the attention cache when the model writes text."""

    name: str
    module: "nn.Module"
    example: "tuple[torch.Tensor, ...]"
    inputs: tuple[TensorSpec, ...]
    outputs: tuple[TensorSpec, ...]
    carry: Mapping[str, str] = field(default_factory=dict[str, str])


class Network(Protocol):
    def pretrained(self, preset: str, folder: Path) -> Checkpoint | None:
        """Write the downloaded weights as a checkpoint in `folder`, or return None if they are trained here."""
        ...

    def build(self, preset: str, *, seed: int = 0) -> "nn.Module":
        """Return the module with weights drawn from that seed."""
        ...

    def budget(self, preset: str) -> Budget: ...

    def training_batches(self, batch_size: int, *, seed: int, device: str) -> Iterator[TorchBatch]:
        """Yield shuffled batches forever. The same seed gives the same order."""
        ...

    def loss(self, outputs: "tuple[torch.Tensor, ...]", batch: TorchBatch) -> "torch.Tensor": ...

    def graphs(self, module: "nn.Module") -> tuple[GraphSource, ...]: ...

    def evaluate(
        self,
        suite: str,
        module: "nn.Module",
        split: Split,
        *,
        device: str,
        limit: int | None = None,
        reference: "nn.Module | None" = None,
        permit: HoldoutPermit | None = None,
    ) -> QualityTable:
        """Same table as `ModelFamily.evaluate`, computed on the device that holds the module."""
        ...
