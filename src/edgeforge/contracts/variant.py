"""How to make a variant and where to run it."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from edgeforge.contracts.artifact import Step
from edgeforge.contracts.precision import Precision


class DeviceKind(StrEnum):
    CPU = "cpu"
    CUDA = "cuda"


@dataclass(frozen=True, slots=True)
class Device:
    kind: DeviceKind = DeviceKind.CPU
    threads: int = 1
    index: int = 0

    def __post_init__(self) -> None:
        if self.threads < 1 or self.index < 0:
            raise ValueError("a device has at least one thread, and its number is zero or more")


@dataclass(frozen=True, slots=True)
class CalibrationSpec:
    size: int = 128
    draw: int = 0  # which one of the repeated draws; the runner adds the seed of the experiment
    strategy: str = "stratified"  # or a biased one, kept as a bad control
    criterion: str = "max"  # "percentile:99.99", "mse", "kl:2048"


@dataclass(frozen=True, slots=True)
class VariantSpec:
    """Checkpoint -> transforms -> recipe -> artifact. The seed comes from the experiment."""

    name: str
    family: str
    preset: str
    transforms: tuple[Step, ...] = ()
    recipe: Step = field(default_factory=lambda: Step("onnx_float"))
    precision: Precision = field(default_factory=Precision)
    calibration: CalibrationSpec | None = None
    exceptions: Mapping[str, Precision] = field(default_factory=dict[str, Precision])  # layer -> its own precision
    artifact: str | None = None  # sha256 of one that is already in the store: nothing is built
    engines: tuple[str, ...] = ()  # labels of the ones that run it, because each engine wants its own file; empty: all


@dataclass(frozen=True, slots=True)
class EngineSpec:
    """One engine of the experiment. `simulated`, PyTorch imitating the arithmetic, can go next to the real ones."""

    engine: Step
    device: Device = field(default_factory=Device)
    name: str = ""  # only needed to tell apart two rows of the same engine and device

    @property
    def label(self) -> str:
        return self.name or f"{self.engine.name}-{self.device.kind}"
