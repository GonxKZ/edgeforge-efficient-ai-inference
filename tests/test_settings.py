"""Three folders and nothing else."""

from pathlib import Path

import pytest

from edgeforge.settings import Folders

NAMES = ("EDGEFORGE_HOME", "EDGEFORGE_DATA", "EDGEFORGE_STORE", "EDGEFORGE_RESULTS")


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ({}, (".edgeforge/data", ".edgeforge/store", "results")),
        ({"EDGEFORGE_HOME": "/big"}, ("/big/data", "/big/store", "results")),
        ({"EDGEFORGE_HOME": "/big", "EDGEFORGE_DATA": "/shared"}, ("/shared", "/big/store", "results")),
        ({"EDGEFORGE_STORE": "s", "EDGEFORGE_RESULTS": "r"}, (".edgeforge/data", "s", "r")),
    ],
)
def test_folders(monkeypatch: pytest.MonkeyPatch, given: dict[str, str], expected: tuple[str, str, str]) -> None:
    for name in NAMES:
        monkeypatch.delenv(name, raising=False)
    for name, value in given.items():
        monkeypatch.setenv(name, value)
    assert Folders.from_environment() == Folders(*map(Path, expected))
