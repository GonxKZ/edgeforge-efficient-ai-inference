"""The program as it is used: an order, its exit code and what it writes."""

import sys
from collections.abc import Callable
from dataclasses import dataclass

import pytest

from edgeforge.cli.main import main


@dataclass(frozen=True, slots=True)
class Shown:
    code: int
    out: str
    err: str


@pytest.fixture
def edgeforge(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> Callable[..., Shown]:
    def order(*arguments: object) -> Shown:
        monkeypatch.setattr(sys, "argv", ["edgeforge", *map(str, arguments)])
        with pytest.raises(SystemExit) as end:
            main()
        written = capsys.readouterr()
        return Shown(int(end.value.code or 0), written.out, written.err)

    return order
