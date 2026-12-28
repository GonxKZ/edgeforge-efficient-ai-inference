"""python -m edgeforge.worker: one JSON request per line on stdin, one JSON answer per line on stdout."""

import importlib
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO, cast

from edgeforge import registry, serde
from edgeforge.contracts.artifact import Artifact
from edgeforge.contracts.engine import CellSpec
from edgeforge.contracts.measurement import LoadTimes, MemoryUse
from edgeforge.contracts.worker import OpenCell, Opened, WorkerFailure, WorkerReply, WorkerRequest
from edgeforge.store.files import keep, open_artifact, recall, remember
from edgeforge.worker import memory


@dataclass(frozen=True, slots=True)
class Prepare:
    cell: CellSpec
    store: str


@dataclass(frozen=True, slots=True)
class Open:
    cell: CellSpec
    store: str
    ready: str  # sha256 of the file to open: the one of the cell, or what the engine compiled from it
    trace: bool


def prepare_cell(asked: Prepare) -> str:
    """Compile the file for this machine, once: the key holds the versions and the card that the engine declares."""
    spec, store = asked.cell, Path(asked.store)
    engine, artifact = registry.engine(spec.target.engine), open_artifact(store / spec.artifact)
    if reason := engine.refuses(artifact, spec.target.device, graph=spec.graph):
        raise ValueError(reason)
    key = serde.fingerprint({"compiled": spec.artifact, "engine": engine.info, "device": spec.target.device})
    if (known := recall(store, key, Artifact)) is None:
        with TemporaryDirectory(prefix="work-", dir=store) as folder:
            known = remember(store, key, keep(engine.prepare(artifact, spec.target.device, Path(folder)), store))
    return known.sha256


def open_cell(asked: Open) -> OpenCell:
    spec = asked.cell
    family = registry.family(spec.family)
    artifact = open_artifact(Path(asked.store) / asked.ready)
    before = time.perf_counter_ns()
    engine = registry.engine(spec.target.engine)
    imported = time.perf_counter_ns()
    if reason := engine.refuses(artifact, spec.target.device, graph=spec.graph):
        raise ValueError(reason)
    resident = memory.resident()
    memory.forget_peak()
    started = time.perf_counter_ns()
    session = engine.load(artifact, spec.target.device, graph=spec.graph, trace=asked.trace)
    created = time.perf_counter_ns()
    inputs = family.inputs(graph=spec.graph, batch=spec.batch, length=spec.length, seed=spec.seed)
    ready = time.perf_counter_ns()
    session.run(inputs)
    answered = time.perf_counter_ns()
    load = LoadTimes(imported - before, created - started, answered - ready, cold=False)
    opened = Opened(engine.info, load, MemoryUse(resident, memory.peak(), memory.resident()))
    return OpenCell(spec, family, artifact, session, opened)


class Worker:
    def __init__(self) -> None:
        self._cell: OpenCell | None = None

    def answer(self, request: WorkerRequest) -> object:
        if request.operation == "prepare":
            return prepare_cell(serde.rebuild(Prepare, dict(request.arguments)))
        if request.operation == "open":
            self._cell = open_cell(serde.rebuild(Open, dict(request.arguments)))
            return self._cell.opened
        if self._cell is None:
            raise RuntimeError("a cell must be open first")
        module = importlib.import_module(registry.modules("edgeforge.worker.operations")[request.operation])
        arguments = serde.rebuild(cast(type[object], module.Arguments), dict(request.arguments))
        return cast(Callable[[OpenCell, object], object], module.run)(self._cell, arguments)


def serve(source: TextIO, target: TextIO) -> None:
    worker = Worker()
    for line in source:
        request = serde.loads(WorkerRequest, line.encode())
        if request.operation == "close":
            return
        try:
            reply = WorkerReply(result=serde.plain(worker.answer(request)))
        except Exception as error:  # the parent decides what a failed cell means
            reply = WorkerReply(failure=WorkerFailure(type(error).__name__, str(error)[:2000]))
        target.write(serde.dumps(reply, indent=None).decode() + "\n")
        target.flush()


def main() -> None:
    """Whatever a library prints goes to stderr and never breaks the protocol."""
    answers = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    serve(sys.stdin, answers)


if __name__ == "__main__":
    main()
