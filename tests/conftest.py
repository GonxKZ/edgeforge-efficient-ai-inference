"""What several tests share."""

from pathlib import Path

import pytest

from edgeforge.contracts.artifact import Checkpoint
from edgeforge.registry import family
from edgeforge.settings import Folders
from edgeforge.store import weights


@pytest.fixture(autouse=True)
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Folders:
    """Empty folders for each test, also for what reads them from the environment."""
    for name in ("DATA", "STORE", "RESULTS"):
        monkeypatch.setenv(f"EDGEFORGE_{name}", str(tmp_path / name.lower()))
    return Folders.from_environment()


@pytest.fixture
def untrained(tmp_path: Path) -> Checkpoint:
    """The smallest network, with the weights of its seed."""
    module = family("synthetic").network().build("tiny", seed=3)
    return weights.save(module, "synthetic", "tiny", tmp_path / "untrained")
