"""What engines have done to us: die, print where they should not, overflow and answer well only the first example."""

import os
import signal
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from edgeforge import serde
from edgeforge.contracts.arrays import Json, TensorMap
from edgeforge.contracts.artifact import Artifact
from edgeforge.contracts.engine import Engine, EngineInfo, ExecutionReport, Session
from edgeforge.contracts.variant import Device
from edgeforge.engines.onnxruntime.engine import Options as RealOptions
from edgeforge.engines.onnxruntime.engine import OrtEngine

NOT_NUMBERS = np.array([np.nan, np.inf, -np.inf], np.float32)


@dataclass(frozen=True, slots=True)
class Options:
    fault: Literal["dies", "prints", "first_only", "overflows", "does_not_load"]
    after: int = 0  # right answers before the fault


class FaultySession:
    def __init__(self, real: Session, options: Options) -> None:
        self._real, self._options, self._left = real, options, options.after

    def run(self, inputs: TensorMap) -> TensorMap:
        answer = self._real.run(inputs)
        self._left -= 1
        if self._left >= 0:
            return answer
        if self._options.fault == "dies":
            os.kill(os.getpid(), signal.SIGKILL)
        if self._options.fault == "prints":
            os.write(1, b'{"result": "a library that talks too much"}\n')
        if self._options.fault == "first_only":
            return {name: np.concatenate([value[:1], np.zeros_like(value[1:])]) for name, value in answer.items()}
        if self._options.fault == "overflows":
            return {name: np.resize(NOT_NUMBERS, value.shape) for name, value in answer.items()}
        return answer

    def sibling(self) -> Session:
        return FaultySession(self._real.sibling(), self._options)

    def report(self) -> ExecutionReport:
        return self._real.report()

    def close(self) -> None:
        self._real.close()


class FaultyEngine(OrtEngine):
    def __init__(self, options: Options) -> None:
        super().__init__(RealOptions())
        self._faults = options

    @property
    def info(self) -> EngineInfo:
        return replace(super().info, name="faulty")

    def load(self, artifact: Artifact, device: Device, *, graph: str = "main", trace: bool = False) -> Session:
        if self._faults.fault == "does_not_load":
            raise RuntimeError(f"cannot open {artifact.root / 'main.onnx'}")
        return FaultySession(super().load(artifact, device, graph=graph, trace=trace), self._faults)


def create(parameters: Mapping[str, Json]) -> Engine:
    return FaultyEngine(serde.rebuild(Options, dict(parameters)))
