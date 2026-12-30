"""Its compiled file is the same one with a note of the card, which is taken from the environment."""

import os
import shutil
import signal
import time
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

from edgeforge import provenance
from edgeforge.contracts.arrays import Json
from edgeforge.contracts.artifact import Artifact
from edgeforge.contracts.engine import Engine, EngineInfo, Session
from edgeforge.contracts.variant import Device
from edgeforge.engines.onnxruntime.engine import Options, OrtEngine
from edgeforge.store.files import record


class CompiledEngine(OrtEngine):
    @property
    def info(self) -> EngineInfo:
        card = os.environ.get("CARD", "one")
        return replace(super().info, name="compiled", reads=("onnx", "compiled"), versions={"card": card})

    def prepare(self, artifact: Artifact, device: Device, workdir: Path) -> Artifact:
        for file in artifact.files:
            shutil.copy2(artifact.root / file.path, workdir / file.path)
        if self.info.versions["card"] == "broken":
            os.kill(os.getpid(), signal.SIGKILL)
        (workdir / "card.txt").write_text(self.info.versions["card"], encoding="utf-8")
        stamp = provenance.stamp(started=time.time(), parents=(artifact.sha256,))
        files = (*artifact.files, record(workdir, "card.txt"))
        return replace(artifact, format="compiled", root=workdir, files=files, portable=False, provenance=stamp)

    def load(self, artifact: Artifact, device: Device, *, graph: str = "main", trace: bool = False) -> Session:
        if artifact.format != "compiled":
            raise RuntimeError("the file was not compiled")
        return super().load(artifact, device, graph=graph, trace=trace)


def create(parameters: Mapping[str, Json]) -> Engine:
    return CompiledEngine(Options())
