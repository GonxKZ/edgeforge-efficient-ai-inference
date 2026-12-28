"""Raw samples and the scenario that produced them."""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from edgeforge.contracts.arrays import Json
from edgeforge.contracts.artifact import Provenance
from edgeforge.contracts.engine import CellSpec
from edgeforge.contracts.quality import Interval

# Same 88 bytes as `edgeforge::measure::Sample`. Times come from CLOCK_MONOTONIC.
SAMPLE = np.dtype(
    [
        ("request", "<i8"),
        ("scheduled_ns", "<i8"),  # when it had to go out: latency is counted from here
        ("sent_ns", "<i8"),
        ("started_ns", "<i8"),
        ("finished_ns", "<i8"),
        ("thread_cpu_ns", "<i8"),
        ("process_cpu_ns", "<i8"),
        ("reference_ns", "<i8"),  # CPU time of the known loop run right after; 0 if it was not run
        ("preemptions", "<i4"),
        ("cpu_first", "<i4"),
        ("cpu_last", "<i4"),
        ("client", "<i4"),
        ("batch", "<i4"),
        ("length", "<i4"),
    ]
)


class MeasurementClass(StrEnum):
    COMPARISON = "comparison"  # CPU time, one thread, shuffled order: neighbours are allowed
    PUBLICATION = "publication"  # wall time: only inside a quiet window


class ScenarioKind(StrEnum):
    ONE_BY_ONE = "one_by_one"
    BATCH = "batch"
    ARRIVALS = "arrivals"
    CONCURRENCY = "concurrency"
    SUSTAINED = "sustained"
    STARTUP = "startup"


@dataclass(frozen=True, slots=True)
class Scenario:
    kind: ScenarioKind
    batch: int = 1
    length: int | None = None
    clients: int = 1
    rate_hz: float | None = None
    max_batch: int = 1  # dynamic batching: how many waiting requests go together
    max_wait_ms: float = 0.0
    min_samples: int = 1024
    min_seconds: float = 60.0


@dataclass(frozen=True, slots=True, eq=False)
class SampleSet:
    """Samples never travel without their class, so no function can publish a p99 from a comparison."""

    kind: MeasurementClass
    scenario: Scenario
    samples: NDArray[np.void]  # dtype SAMPLE

    def __post_init__(self) -> None:
        if self.samples.dtype != SAMPLE:
            raise TypeError("samples must use the SAMPLE layout")


@dataclass(frozen=True, slots=True)
class LoadTimes:
    import_ns: int
    create_ns: int
    first_run_ns: int
    cold: bool  # the file was dropped from the page cache before


@dataclass(frozen=True, slots=True)
class MemoryUse:
    before_bytes: int  # resident memory right before creating the session
    peak_bytes: int
    steady_bytes: int
    device_bytes: int | None = None

    @property
    def own_bytes(self) -> int:
        return self.peak_bytes - self.before_bytes


@dataclass(frozen=True, slots=True)
class WindowCheck:
    """Whether the machine was quiet enough to publish wall times."""

    quiet: bool
    readings: Mapping[str, float]
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Execution:
    """One worker process. Its samples live next to it in `<id>.parquet`."""

    id: str
    campaign: str
    cell: CellSpec
    scenario: Scenario
    kind: MeasurementClass
    round: int
    order: int
    load: LoadTimes
    memory: MemoryUse
    environment: Mapping[str, Json]
    window: WindowCheck | None
    provenance: Provenance


@dataclass(frozen=True, slots=True)
class Comparison:
    """What a campaign concludes about one cell, paired by round with another one."""

    campaign: str
    cell: CellSpec
    against: CellSpec
    scenario: Scenario
    metric: Literal["cpu_time", "device_time", "own_memory"]
    ratio: Interval  # cell / against: below 1 is better
    same: Interval  # the same ratio between the reference and its own copy (A/A)
    detectable: float  # smallest change that this campaign could have told apart
    rounds: int
    verdict: Literal["lower", "higher", "not_distinguished"]


@dataclass(frozen=True, slots=True)
class Metric:
    execution: str
    name: str  # "p99_response_ms", "throughput", "cpu_ms", "energy_dynamic_j"
    interval: Interval
    n: int
    n_effective: float
    method: str
    regime: Literal["stable", "drift", "jump", "none"]
