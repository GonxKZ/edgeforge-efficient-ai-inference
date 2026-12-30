"""What several tests share."""

import sys
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import pytest

import edgeforge.engines
from edgeforge.contracts.artifact import Checkpoint
from edgeforge.registry import family
from edgeforge.settings import Folders
from edgeforge.store import weights
from edgeforge.worker import client

FAKES = Path(__file__).parent / "fakes"


@pytest.fixture(autouse=True)
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Folders:
    """Empty folders for each test, also for what reads them from the environment."""
    for name in ("DATA", "STORE", "RESULTS"):
        monkeypatch.setenv(f"EDGEFORGE_{name}", str(tmp_path / name.lower()))
    return Folders.from_environment()


@pytest.fixture(scope="session")
def session_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("store")


@pytest.fixture
def shared(folders: Folders, session_store: Path, monkeypatch: pytest.MonkeyPatch) -> Folders:
    """The same folders with the store of the session, so that only the first test that needs a network trains it."""
    monkeypatch.setenv("EDGEFORGE_STORE", str(session_store))
    return replace(folders, store=session_store)


@pytest.fixture
def untrained(tmp_path: Path) -> Checkpoint:
    """The smallest network, with the weights of its seed."""
    module = family("synthetic").network().build("tiny", seed=3)
    return weights.save(module, "synthetic", "tiny", tmp_path / "untrained")


@pytest.fixture
def fake_engines(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The engines of `fakes/engines`, for this process and for the workers that it starts."""
    monkeypatch.setattr(edgeforge.engines, "__path__", [*edgeforge.engines.__path__, str(FAKES / "engines")])
    monkeypatch.setattr(client, "COMMAND", (sys.executable, "-P", str(FAKES / "worker.py")))
    known = set(sys.modules)
    yield
    for name in [name for name in set(sys.modules) - known if name.startswith("edgeforge.engines.")]:
        del sys.modules[name]
