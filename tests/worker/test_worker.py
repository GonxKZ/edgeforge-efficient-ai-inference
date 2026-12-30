"""One process per cell: what it answers, how it fails and what it leaves behind."""

import math
import os
import subprocess
import sys
from collections.abc import Mapping
from io import StringIO
from pathlib import Path

import pytest

from edgeforge import registry, serde
from edgeforge.contracts.arrays import Json
from edgeforge.contracts.artifact import Artifact, Step
from edgeforge.contracts.compression import RecipeRequest
from edgeforge.contracts.engine import CellSpec, ExecutionReport, Fidelity
from edgeforge.contracts.precision import Precision
from edgeforge.contracts.variant import EngineSpec
from edgeforge.contracts.worker import WorkerReply, WorkerRequest
from edgeforge.quality.tables import load
from edgeforge.store import weights
from edgeforge.store.files import keep, open_artifact
from edgeforge.worker import client
from edgeforge.worker.__main__ import serve
from edgeforge.worker.client import WorkerClient, WorkerDied, WorkerError, prepare
from edgeforge.worker.operations.evaluate import Written


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("store")


@pytest.fixture(scope="module")
def plain(store: Path) -> Artifact:
    synthetic = registry.family("synthetic")
    checkpoint = weights.save(synthetic.network().build("tiny", seed=0), "synthetic", "tiny", store / "weights")
    asked = RecipeRequest("fp32", synthetic, checkpoint, Precision(), None, {}, {}, store / "work")
    return keep(registry.recipe("onnx_float").build(asked), store)


def cell(artifact: Artifact, engine: str = "onnxruntime", batch: int = 8, **options: Json) -> CellSpec:
    return CellSpec("fp32", "synthetic", artifact.sha256, EngineSpec(Step(engine, options)), batch=batch)


def test_a_cell_answers_from_its_own_process(plain: Artifact, store: Path, tmp_path: Path) -> None:
    target = tmp_path / "answers.npz"
    with WorkerClient(cell(plain), store=store, trace=True) as worker:
        found = worker.call("fidelity", {}, Fidelity)
        asked: dict[str, Json] = {"suite": "stripes", "split": "validation", "target": str(target), "limit": 40}
        assert worker.call("evaluate", asked, Written) == Written(str(target), 40)
        report = worker.call("report", {}, ExecutionReport)
    assert found.sqnr_db > 100
    assert found.agreement == 1
    assert len(load(target).value) == 40
    assert report.share(plain.declared.compute) == 1
    assert worker.opened.engine.name == "onnxruntime"
    assert worker.opened.memory.peak_bytes >= worker.opened.memory.before_bytes > 0
    assert min(worker.opened.load.import_ns, worker.opened.load.create_ns, worker.opened.load.first_run_ns) > 0


CLEAN = """
import json, sys
from edgeforge.worker.__main__ import serve
serve(sys.stdin, open(sys.argv[1], "w"))
print(json.dumps(sorted({"torch", "onnx", "onnxscript", "scipy", "matplotlib"} & set(sys.modules))))
"""


def test_an_onnx_runtime_cell_does_not_load_pytorch_nor_onnx(plain: Artifact, store: Path, tmp_path: Path) -> None:
    """They would take memory and start threads in the process that is measured."""
    spec: Mapping[str, Json] = {"cell": serde.plain(cell(plain)), "store": str(store), "ready": plain.sha256}
    asked = [
        WorkerRequest("open", {**spec, "trace": True}),
        WorkerRequest("fidelity", {}),
        WorkerRequest(
            "evaluate", {"suite": "stripes", "split": "validation", "target": str(tmp_path / "a.npz"), "limit": 8}
        ),
        WorkerRequest("report", {}),
    ]
    lines = "".join(serde.dumps(request, indent=None).decode() + "\n" for request in asked)
    order = (sys.executable, "-P", "-c", CLEAN, str(tmp_path / "replies"))
    shown = subprocess.run(order, input=lines, capture_output=True, text=True, check=True)
    replies = [serde.loads(WorkerReply, line) for line in (tmp_path / "replies").read_bytes().splitlines()]
    assert [reply.failure for reply in replies] == [None] * len(asked)
    assert shown.stdout.strip() == "[]"


@pytest.fixture
def processes(monkeypatch: pytest.MonkeyPatch) -> list[subprocess.Popen[str]]:
    """Every worker that starts, with the environment it was given."""
    started: list[subprocess.Popen[str]] = []

    class Watched(subprocess.Popen[str]):
        def __init__(self, *arguments: object, **options: object) -> None:
            super().__init__(*arguments, **options)  # pyright: ignore[reportArgumentType, reportCallIssue]
            self.environment = options["env"]
            started.append(self)

    monkeypatch.setattr(client.subprocess, "Popen", Watched)
    return started


@pytest.mark.usefixtures("fake_engines")
def test_an_engine_that_does_not_load_leaves_no_process(
    plain: Artifact, store: Path, processes: list[subprocess.Popen[str]]
) -> None:
    with pytest.raises(WorkerError, match=r"RuntimeError: cannot open .*main\.onnx"):
        WorkerClient(cell(plain, "faulty", fault="does_not_load"), store=store)
    assert [process.poll() for process in processes] == [0]


@pytest.mark.usefixtures("fake_engines")
def test_an_engine_that_dies_says_when(plain: Artifact, store: Path, tmp_path: Path) -> None:
    asked: dict[str, Json] = {"suite": "stripes", "split": "validation", "target": str(tmp_path / "a.npz")}
    with WorkerClient(cell(plain, "faulty", fault="dies", after=5), store=store, trace=True) as worker:
        with pytest.raises(WorkerDied, match="exit code -9 during 'evaluate'"):
            worker.call("evaluate", asked, Written)
        with pytest.raises(WorkerDied):
            worker.call("fidelity", {}, Fidelity)
    assert not (tmp_path / "a.npz").exists()
    with pytest.raises(WorkerDied, match="during 'open'"):
        WorkerClient(cell(plain, "faulty", fault="dies"), store=store)


@pytest.mark.usefixtures("fake_engines")
def test_nothing_stays_in_the_temporary_folder(
    plain: Artifact, store: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not even the profile of an engine that dies with it open."""
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "temporary"))
    (tmp_path / "temporary").mkdir()
    worker = WorkerClient(cell(plain, "faulty", fault="dies", after=1), store=store, trace=True)
    assert list((tmp_path / "temporary").glob("*/*/profile*"))
    with worker, pytest.raises(WorkerDied):
        worker.call("fidelity", {}, Fidelity)
    assert list((tmp_path / "temporary").iterdir()) == []


@pytest.mark.usefixtures("fake_engines")
def test_what_a_library_prints_does_not_break_the_answers(plain: Artifact, store: Path) -> None:
    with WorkerClient(cell(plain, "faulty", fault="prints"), store=store) as worker:
        assert worker.call("fidelity", {}, Fidelity).sqnr_db > 100


@pytest.mark.usefixtures("fake_engines")
def test_an_engine_that_only_knows_the_first_example_is_caught(plain: Artifact, store: Path) -> None:
    """OpenVINO 2026.5 did it with one file: right with batches of one, and wrong from the second example on."""
    found: list[float] = []
    for batch in (1, 8):
        with WorkerClient(cell(plain, "faulty", batch, fault="first_only"), store=store) as worker:
            found.append(worker.call("fidelity", {}, Fidelity).sqnr_db)
    assert found[0] > 100
    assert found[1] < 20


@pytest.mark.usefixtures("fake_engines")
def test_an_answer_that_is_not_a_number_is_never_right(plain: Artifact, store: Path, tmp_path: Path) -> None:
    """Half precision gives them when it overflows, and `argmax` says that they are of some class."""
    asked: dict[str, Json] = {"suite": "stripes", "split": "validation", "target": str(tmp_path / "a.npz")}
    with WorkerClient(cell(plain, "faulty", fault="overflows"), store=store) as worker:
        found = worker.call("fidelity", {}, Fidelity)
        with pytest.raises(WorkerError, match="finite numbers: logits"):
            worker.call("evaluate", asked, Written)
    assert found.sqnr_db < -700
    assert math.isfinite(found.max_abs)


@pytest.mark.usefixtures("fake_engines")
def test_an_engine_compiles_once_for_each_card(
    plain: Artifact, store: Path, processes: list[subprocess.Popen[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    ready = prepare(cell(plain, "compiled"), store=store)
    assert ready != plain.sha256
    assert (open_artifact(store / ready).format, open_artifact(store / ready).portable) == ("compiled", False)
    with WorkerClient(cell(plain, "compiled"), store=store) as worker:
        assert worker.call("fidelity", {}, Fidelity).sqnr_db > 100
    assert len(processes) == 3  # compiling never shares the process that answers
    assert prepare(cell(plain, "compiled"), store=store) == ready
    monkeypatch.setenv("CARD", "two")
    assert prepare(cell(plain, "compiled"), store=store) != ready


@pytest.mark.usefixtures("fake_engines")
def test_an_engine_that_dies_while_it_compiles_leaves_nothing_in_the_store(
    plain: Artifact, store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = set(store.iterdir())
    monkeypatch.setenv("CARD", "broken")
    with pytest.raises(WorkerDied, match="exit code -9 during 'prepare'"):
        prepare(cell(plain, "compiled"), store=store)
    assert set(store.iterdir()) == before


def test_the_process_starts_with_a_clean_environment(
    plain: Artifact,
    store: Path,
    tmp_path: Path,
    processes: list[subprocess.Popen[str]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither the libraries of the system nor a module of the working folder get into the measurement."""
    (tmp_path / "json.py").write_text("raise SystemExit('a file of the working folder')", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/other")
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")
    with WorkerClient(cell(plain), store=store):
        given = Path(f"/proc/{processes[0].pid}/environ").read_text(encoding="utf-8").split("\0")
    assert not [line for line in given if line.startswith("LD_LIBRARY_PATH=")]
    assert "ORT_DISABLE_TELEMETRY=0" in given  # what the person decided
    assert not (tmp_path / "__pycache__").exists()


def test_a_changed_file_is_not_opened(plain: Artifact, store: Path, tmp_path: Path) -> None:
    kept = keep(plain, tmp_path)
    (kept.root / "main.onnx").write_bytes(b"another model")
    with pytest.raises(WorkerError, match="CorruptFile"):
        WorkerClient(cell(plain), store=tmp_path)


def test_every_mistake_is_an_answer_and_the_process_goes_on() -> None:
    asked = [WorkerRequest("fidelity", {}), WorkerRequest("open", {"cel": 1}), WorkerRequest("close", {})]
    written = StringIO()
    serve(StringIO("".join(serde.dumps(request, indent=None).decode() + "\n" for request in asked)), written)
    replies = [serde.loads(WorkerReply, line.encode()) for line in written.getvalue().splitlines()]
    failures = [reply.failure for reply in replies if reply.failure is not None]
    assert [failure.kind for failure in failures] == ["RuntimeError", "Unreadable"]


def test_an_operation_that_does_not_exist(plain: Artifact, store: Path) -> None:
    with WorkerClient(cell(plain), store=store) as worker, pytest.raises(WorkerError, match="'fly'"):
        worker.call("fly", {}, Fidelity)


def test_the_test_split_needs_its_permit_also_here(plain: Artifact, store: Path, tmp_path: Path) -> None:
    asked: dict[str, Json] = {"suite": "stripes", "split": "test", "target": str(tmp_path / "a.npz")}
    with WorkerClient(cell(plain), store=store) as worker:
        with pytest.raises(WorkerError, match="HoldoutRefused"):
            worker.call("evaluate", asked, Written)
        by_hand: dict[str, Json] = {"family": "synthetic", "ledger": os.fspath(tmp_path / "synthetic.json")}
        with pytest.raises(WorkerError, match="HoldoutRefused"):
            worker.call("evaluate", {**asked, "permit": by_hand}, Written)
