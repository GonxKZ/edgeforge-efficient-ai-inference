"""Answers made up for each case."""

from collections.abc import Callable, Sequence
from dataclasses import replace

import numpy as np
import pytest

from edgeforge.contracts.artifact import Step
from edgeforge.contracts.engine import CellSpec
from edgeforge.contracts.quality import GatePolicy, QualityTable, Split, SuitePolicy, SuiteSpec
from edgeforge.contracts.variant import EngineSpec

type Answers = Callable[..., QualityTable]
type Cell = Callable[..., CellSpec]

ACCURACY = SuiteSpec("accuracy", "accuracy", "binary", "higher", "difference", "points", "class", "example")


@pytest.fixture
def table() -> Answers:
    """Which examples were right, one after another."""

    def build(right: Sequence[bool], suite: SuiteSpec = ACCURACY, sha256: str = "d" * 64) -> QualityTable:
        value, row = np.asarray(right, np.float64), np.arange(len(right))
        return QualityTable(
            suite=suite,
            split=Split.VALIDATION,
            data_sha256=sha256,
            example=row,
            value=value,
            weight=np.ones(len(right)),
            group=(row % 2).astype(np.int32),
            cluster=row.astype(np.int32),
            group_names=("even", "odd"),
            answer=value.astype(np.int64),
            extra={},
        )

    return build


@pytest.fixture
def cell() -> Cell:
    def build(variant: str, **changes: object) -> CellSpec:
        plain = CellSpec(variant, "vision", variant[0] * 64, EngineSpec(Step("onnxruntime")))
        return replace(plain, **changes)

    return build


@pytest.fixture
def policy() -> GatePolicy:
    return GatePolicy("vision", 20.0, (SuitePolicy("accuracy", 0.005, 0.01),))
