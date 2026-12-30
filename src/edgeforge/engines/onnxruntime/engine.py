"""ONNX Runtime on the CPU. The report is read from its own profile, not from what was asked."""

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal, cast

from edgeforge import serde
from edgeforge.contracts.arrays import Json, TensorMap
from edgeforge.contracts.artifact import Artifact
from edgeforge.contracts.engine import (
    Engine,
    EngineInfo,
    ExecutionReport,
    OperatorRun,
    ProviderFallback,
    Session,
    TraceDisabled,
)
from edgeforge.contracts.precision import DType, Precision
from edgeforge.contracts.variant import Device, DeviceKind
from edgeforge.ort import CPU, VERSION, Native

Kind = Literal["conv", "matmul", "attention", "convert", "other"]
INTEGER: dict[str, Kind] = {
    "QLinearConv": "conv",
    "ConvInteger": "conv",
    "QLinearMatMul": "matmul",
    "QGemm": "matmul",
    "MatMulIntegerToFloat": "matmul",
    "MatMulInteger": "matmul",
    "DynamicQuantizeMatMul": "matmul",
}
FLOATING: dict[str, Kind] = {
    "Conv": "conv",
    "FusedConv": "conv",
    "MatMul": "matmul",
    "Gemm": "matmul",
    "FusedMatMul": "matmul",
}
TYPES = {"float": DType.FP32, "float16": DType.FP16, "bfloat16": DType.BF16}


@dataclass(frozen=True, slots=True)
class Options:
    optimization: Literal["all", "none"] = "all"  # "none" keeps the simulated arithmetic of the Q/DQ file


class OrtSession:
    def __init__(
        self, session: Native, declared: Precision, options: Options, *, trace: TemporaryDirectory[str] | None = None
    ) -> None:
        self._session, self._declared, self._options, self._trace = session, declared, options, trace

    def run(self, inputs: TensorMap) -> TensorMap:
        return self._session.run(inputs)

    def sibling(self) -> Session:
        return OrtSession(self._session, self._declared, self._options)  # one InferenceSession serves many threads

    def report(self) -> ExecutionReport:
        if self._trace is None:
            raise TraceDisabled("only a session opened with trace=True tells what it ran, and only once")
        with self._trace:  # the profile can take many megabytes: its folder goes as soon as it is read
            path = self._session.end_profiling()
            events = cast(list[dict[str, Any]], json.loads(path.read_text(encoding="utf-8")))
        self._trace = None
        rows = {
            e["name"]: _operator(e)
            for e in events
            if e.get("cat") == "Node" and str(e["name"]).endswith("_kernel_time")
        }
        effective = cast(Mapping[str, Json], serde.plain(self._options))
        return ExecutionReport(
            self._declared, tuple(rows.values()), self._session.providers, effective, (), {"onnxruntime": VERSION}
        )

    def close(self) -> None:
        del self._session
        if self._trace is not None:
            self._trace.cleanup()


def _operator(event: Mapping[str, Any]) -> OperatorRun:
    arguments = cast(Mapping[str, Any], event["args"])
    kernel = str(arguments["op_name"])
    shapes = cast(list[dict[str, Any]], arguments.get("input_type_shape", []))
    entering = next(iter(shapes[0]), "") if shapes else ""
    compute = DType.INT8.value if kernel in INTEGER else str(TYPES.get(entering, entering))
    kind = (INTEGER | FLOATING).get(kernel, "other")
    name = str(event["name"]).removesuffix("_kernel_time")
    return OperatorRun(name, kind, kernel, str(arguments.get("provider", "")), compute, None, int(event["dur"]) * 1000)


class OrtEngine:
    def __init__(self, options: Options) -> None:
        self._options = options

    @property
    def info(self) -> EngineInfo:
        options = cast(Mapping[str, Json], serde.plain(self._options))
        return EngineInfo(
            "onnxruntime",
            {"onnxruntime": VERSION},
            {"onnxruntime": "MIT"},
            ("onnx",),
            (DeviceKind.CPU,),
            options,
            "disabled" if os.environ.get("ORT_DISABLE_TELEMETRY") == "1" else "unknown",
        )

    def refuses(self, artifact: Artifact, device: Device, *, graph: str = "main") -> str | None:
        if artifact.format not in self.info.reads:
            return f"it does not read '{artifact.format}'"
        return None if device.kind in self.info.devices else f"it does not run on '{device.kind}'"

    def prepare(self, artifact: Artifact, device: Device, workdir: Path) -> Artifact:
        return artifact

    def load(self, artifact: Artifact, device: Device, *, graph: str = "main", trace: bool = False) -> Session:
        folder = TemporaryDirectory(prefix="edgeforge-") if trace else None
        profile = Path(folder.name) / "profile" if folder else None
        optimize = self._options.optimization == "all"
        session = Native(
            artifact.root / artifact.graphs[graph].file, threads=device.threads, optimize=optimize, profile=profile
        )
        if session.providers != (CPU,):
            raise ProviderFallback(f"asked for {CPU}, got {session.providers}")
        return OrtSession(session, artifact.declared, self._options, trace=folder)


def create(parameters: Mapping[str, Json]) -> Engine:
    return OrtEngine(serde.rebuild(Options, dict(parameters)))
