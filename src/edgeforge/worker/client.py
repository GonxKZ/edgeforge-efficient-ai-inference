"""The other end: starts the process with a clean environment and turns its answers into contracts."""

import os
import subprocess
import sys
from collections.abc import Mapping
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Self

from edgeforge import registry, serde
from edgeforge.contracts.arrays import Json
from edgeforge.contracts.engine import CellSpec, EngineError
from edgeforge.contracts.plugin import PluginKind
from edgeforge.contracts.worker import Opened, WorkerReply, WorkerRequest

COMMAND = (sys.executable, "-P", "-m", "edgeforge.worker")  # -P: no module is taken from the working folder
SYSTEM_LIBRARIES = ("LD_LIBRARY_PATH", "CUDA_HOME")  # they hide a library that is missing from the environment


class WorkerError(EngineError):
    """The process answered with a failure. `kind` is the name of the class that it had there."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(f"{kind}: {message}")
        self.kind = kind


class WorkerDied(EngineError):
    """The process ended without an answer: a signal, or no memory left."""


class _Process:
    def __init__(self) -> None:
        # Its own temporary folder: an engine that dies leaves there its profile, which can take many megabytes.
        self._scratch = TemporaryDirectory(prefix="edgeforge-")
        environment = {k: v for k, v in os.environ.items() if k not in SYSTEM_LIBRARIES}
        self._process = subprocess.Popen(
            COMMAND,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            encoding="utf-8",
            env=environment | {"TMPDIR": self._scratch.name},
        )

    def call[T](self, operation: str, arguments: Mapping[str, Json], result: type[T]) -> T:
        if self._process.stdin is None or self._process.stdout is None:
            raise WorkerDied("the pipes are closed")
        try:
            self._process.stdin.write(serde.dumps(WorkerRequest(operation, arguments), indent=None).decode() + "\n")
            self._process.stdin.flush()
            line = self._process.stdout.readline()
        except BrokenPipeError:
            line = ""
        if not line:
            raise WorkerDied(f"exit code {self._process.wait()} during '{operation}'")
        reply = serde.loads(WorkerReply, line.encode())
        if reply.failure is not None:
            raise WorkerError(reply.failure.kind, reply.failure.message)
        return serde.rebuild(result, reply.result)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        """Closing its input ends the process. One that is busy is killed: after a minute, or now if we have to end."""
        patience = 60 if error is None or isinstance(error, Exception) else 1
        with self._scratch:
            for pipe in (self._process.stdin, self._process.stdout):
                if pipe is not None:
                    with suppress(BrokenPipeError):  # it died with a request on its way
                        pipe.close()
            try:
                self._process.wait(timeout=patience)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()


def prepare(cell: CellSpec, *, store: Path) -> str:
    """Let the engine compile the file in a process of its own, once per machine; return the sha256 to open.

    The folder where it works is of this side: an engine that dies, or that is killed, deletes nothing.
    """
    root = store.resolve()
    with TemporaryDirectory(prefix="work-", dir=root) as workdir, _Process() as process:
        return process.call("prepare", {"cell": serde.plain(cell), "store": str(root), "workdir": workdir}, str)


class WorkerClient(_Process):
    """One open cell. `ready` is what `prepare` returned; without it, an engine that compiles does it now."""

    def __init__(self, cell: CellSpec, *, store: Path, trace: bool = False, ready: str | None = None) -> None:
        if ready is None:
            compiles = registry.card(PluginKind.ENGINE, cell.target.engine.name).compiles
            ready = prepare(cell, store=store) if compiles else cell.artifact
        super().__init__()
        arguments: dict[str, Json] = {"cell": serde.plain(cell), "store": str(store.resolve()), "ready": ready}
        try:
            self.opened = self.call("open", {**arguments, "trace": trace}, Opened)
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)  # nobody else has this process yet
            raise
