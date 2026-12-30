"""Answers per example, and what the gate decides with them."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from edgeforge.contracts.engine import CellSpec


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST = "test"


@dataclass(frozen=True, slots=True)
class SuiteSpec:
    """One quality measure of a family. The first suite of the family decides."""

    name: str
    metric: str  # "accuracy", "mae", "nll"
    kind: Literal["binary", "continuous"]  # Tango's test, or paired bootstrap
    better: Literal["higher", "lower"]
    margin: Literal["difference", "ratio"]  # what the margin of the policy means
    unit: str  # "points", "%", "nats"
    group: str | None  # "class", "client", "phenomenon"
    cluster: str  # what the bootstrap draws again: "example", "client", "document"


@dataclass(frozen=True, slots=True, eq=False)
class QualityTable:
    """What one model did with each example. The gate and the report read nothing else.

    The metric is `value.sum() / weight.sum()`. Two tables can be paired only if
    `suite`, `split`, `data_sha256` and `example` are the same.
    """

    suite: SuiteSpec
    split: Split
    data_sha256: str
    example: NDArray[np.int64]
    value: NDArray[np.float64]  # 0 or 1 if binary; otherwise a sum over `weight` items
    weight: NDArray[np.float64]
    group: NDArray[np.int32]
    cluster: NDArray[np.int32]
    group_names: tuple[str, ...]
    answer: NDArray[np.int64] | None  # the decision, if there is one: it counts the answers that change
    extra: Mapping[str, NDArray[np.float64]]  # informs and never decides: KL, total variation


@dataclass(frozen=True, slots=True)
class HoldoutPermit:
    """The only key to the test split. `edgeforge.quality.holdout` writes the ledger before issuing one.

    The ledger names every cell that will be judged; whoever reads the test split looks it up again there.
    """

    family: str
    ledger: Path


class Verdict(StrEnum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    INSUFFICIENT = "insufficient"


@dataclass(frozen=True, slots=True)
class Interval:
    value: float
    lower: float
    upper: float
    confidence: float = 0.95


@dataclass(frozen=True, slots=True)
class SuitePolicy:
    """Margins in the unit of the suite. They are written before the test split is opened."""

    suite: str
    equivalent: float
    acceptable: float
    worst_group: float | None = None  # the most that any one group may lose, as measured: a limit, not a test


@dataclass(frozen=True, slots=True)
class GatePolicy:
    """`configs/quality/<family>.toml`."""

    family: str
    minimum_sqnr_db: float  # to what the file should answer; below it the engine is computing something else
    suites: tuple[SuitePolicy, ...]
    baselines: tuple[str, ...] = ()  # simple methods that a published model must beat
    alpha: float = 0.05
    power: float = 0.8

    def __post_init__(self) -> None:
        if not self.suites or len({suite.suite for suite in self.suites}) < len(self.suites):
            raise ValueError("a policy names at least one suite, and none twice")
        if not (0 < self.alpha < 0.5 and 0 < self.power < 1):
            raise ValueError("alpha goes from 0 to 0.5, and power from 0 to 1")


@dataclass(frozen=True, slots=True)
class CheckResult:
    name: str
    test: Literal["tango", "paired_bootstrap", "worst_group", "baseline", "cpu_ratio"]
    loss: Interval  # positive means worse than the reference, in the unit of the suite; no width in `worst_group`
    margin: float
    alpha: float
    n: int
    changed: float | None  # share of answers that differ
    needed: int | None  # examples that would settle an insufficient check
    verdict: Verdict


@dataclass(frozen=True, slots=True)
class GateDecision:
    """It holds for one file in one engine: the same file can answer something else in another."""

    cell: CellSpec
    against: CellSpec  # the original, or the control of a variant that trains
    policy_sha256: str
    data_sha256: Mapping[str, str]  # suite -> hash of the examples
    split: Split
    grade: Literal["equivalent", "acceptable"] | None
    checks: tuple[CheckResult, ...]
    judged_together: int  # cells chosen among with these same data; alpha is divided by it
    decided_at: str

    @property
    def verdict(self) -> Verdict:
        found = {check.verdict for check in self.checks}
        if Verdict.REJECTED in found:
            return Verdict.REJECTED
        return Verdict.ACCEPTED if found == {Verdict.ACCEPTED} else Verdict.INSUFFICIENT

    @property
    def exit_code(self) -> int:
        return {Verdict.ACCEPTED: 0, Verdict.REJECTED: 1, Verdict.INSUFFICIENT: 2}[self.verdict]
