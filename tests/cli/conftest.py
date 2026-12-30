"""The program as it is used: an order, its exit code and what it writes."""

import signal
import sys
import tempfile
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
    temporary, stop = tempfile.gettempdir(), signal.getsignal(signal.SIGTERM)

    def order(*arguments: object) -> Shown:
        monkeypatch.setattr(sys, "argv", ["edgeforge", *map(str, arguments)])
        monkeypatch.setenv("TMPDIR", temporary)  # the program changes both, and in a test something else comes later
        monkeypatch.setattr(tempfile, "tempdir", temporary)
        with pytest.raises(SystemExit) as end:
            main()
        signal.signal(signal.SIGTERM, stop)
        written = capsys.readouterr()
        return Shown(int(end.value.code or 0), written.out, written.err)

    return order
