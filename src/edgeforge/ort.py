"""The only file that touches the untyped surface of ONNX Runtime."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnxruntime

from edgeforge.contracts.arrays import Tensor, TensorMap

VERSION: str = onnxruntime.__version__
CPU = "CPUExecutionProvider"
_ORT = cast(Any, onnxruntime)


def _has_vnni() -> bool:
    """Say whether this processor has the instructions that add the products of 8 bits directly in 32."""
    lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    flags = {flag for line in lines if line.startswith("flags") for flag in line.split()}
    return "avx512_vnni" in flags or "avx_vnni" in flags


VNNI = _has_vnni()


class Native:
    """An InferenceSession with the options that this project always sets."""

    def __init__(
        self,
        model: Path | bytes,
        *,
        threads: int = 1,
        optimize: bool = True,
        profile: Path | None = None,
        providers: Sequence[tuple[str, Mapping[str, str]]] = ((CPU, {}),),
        config: Mapping[str, str] | None = None,  # entries of the session, such as "session.disable_cpu_ep_fallback"
        operators: Sequence[Path] = (),  # libraries with our own operators
        arena: bool = True,
    ) -> None:
        options = _ORT.SessionOptions()
        options.intra_op_num_threads = threads
        options.enable_cpu_mem_arena = arena
        always = {
            "session.intra_op.allow_spinning": "0",
            # Without VNNI it adds two products in 16 bits, where the largest ones do not fit, and answers wrong without
            # a warning. This makes it use others, slower and exact: also with VNNI, which does not need them.
            "session.x64quantprecision": "0" if VNNI else "1",
        }
        for key, value in (always | dict(config or {})).items():
            options.add_session_config_entry(key, value)
        if not optimize:
            options.graph_optimization_level = _ORT.GraphOptimizationLevel.ORT_DISABLE_ALL
        if profile is not None:
            options.enable_profiling, options.profile_file_prefix = True, str(profile)
        for library in operators:
            options.register_custom_ops_library(str(library))
        source = model if isinstance(model, bytes) else str(model)
        wanted = [(name, dict(values)) for name, values in providers]
        self._session = _ORT.InferenceSession(source, options, providers=wanted, enable_fallback=0)
        self.providers = tuple(cast(list[str], self._session.get_providers()))
        self.outputs = tuple(str(o.name) for o in self._session.get_outputs())

    def run(self, inputs: TensorMap, names: Sequence[str] | None = None) -> dict[str, Tensor]:
        wanted = list(self.outputs if names is None else names)
        return dict(zip(wanted, cast(list[np.ndarray], self._session.run(wanted, dict(inputs))), strict=True))

    def end_profiling(self) -> Path:
        return Path(str(self._session.end_profiling()))
