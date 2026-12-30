"""What the program answers when the order is wrong. No failure may look like a verdict of the gate."""

import os
import signal
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from edgeforge.cli import main

CONFIGS = Path(__file__).parents[2] / "configs"
SPEC, POLICY = CONFIGS / "experiments/synthetic.toml", CONFIGS / "quality/synthetic.toml"
Order = Callable[..., Any]


def test_every_command_explains_itself(edgeforge: Order) -> None:
    shown = edgeforge("--help")
    assert shown.code == 0
    for name in ("compare", "doctor", "export", "fetch", "infer"):
        assert f"  {name}" in shown.out
        assert edgeforge(name, "--help").out.startswith(f"Usage: edgeforge {name}")


def test_an_order_that_is_not_understood_ends_with_three(edgeforge: Order) -> None:
    for order in (("compare",), ("compress",), ("compare", SPEC, POLICY, "--device", "abacus")):
        shown = edgeforge(*order)
        assert (shown.code, shown.out) == (main.FAILED, "")
        assert "Error: " in shown.err


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (("reference = ", "limits = 20\nreference = "), "ExperimentSpec does not have: limits"),
        (("reference = ", "referense = "), "reference: Field required"),
        (('preset = "tiny"', 'preset = "huge"'), "'huge' is not a network of 'synthetic': tiny"),
        (('"onnxruntime"', '"abacus"'), "'abacus' is not one of the engines: onnxruntime"),
        (("[[variants]]", "[[variants"), "Expected ']]'"),
    ],
)
def test_a_mistake_in_a_file_is_told_without_a_traceback(
    edgeforge: Order, tmp_path: Path, change: tuple[str, str], reason: str
) -> None:
    wrong = tmp_path / "wrong.toml"
    wrong.write_text(SPEC.read_text(encoding="utf-8").replace(*change), encoding="utf-8")
    shown = edgeforge("compare", wrong, POLICY)
    assert shown.code == main.FAILED
    assert reason in shown.err
    assert "Traceback" not in shown.err
    assert shown.out == ""


def test_a_file_that_is_not_there(edgeforge: Order, tmp_path: Path) -> None:
    shown = edgeforge("compare", tmp_path / "nothing.toml", POLICY)
    assert (shown.code, "nothing.toml" in shown.err, "Traceback" in shown.err) == (main.FAILED, True, False)


def test_a_mistake_of_the_program_is_not_hidden(edgeforge: Order, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*, standalone_mode: bool) -> None:
        raise ZeroDivisionError("nobody expected this")

    monkeypatch.setattr(main, "build", lambda: broken)
    shown = edgeforge("doctor")
    assert shown.code == main.FAILED
    assert "Traceback" in shown.err
    assert "nobody expected this" in shown.err


def test_doctor_lists_every_component(edgeforge: Order) -> None:
    shown = edgeforge("doctor")
    assert shown.code == 0
    lines = shown.out.splitlines()
    assert [line for line in lines if not line.startswith(" ")] == ["engines", "families", "transforms", "recipes"]
    assert any(line.split()[:2] == ["onnxruntime", "ready"] for line in lines)


def test_fetch_says_when_there_is_nothing_to_download(edgeforge: Order) -> None:
    assert edgeforge("fetch", "synthetic").out == "synthetic has nothing to download\n"
    wrong = edgeforge("fetch", "nothing")
    assert (wrong.code, "is not one of the families" in wrong.err) == (main.FAILED, True)


STUCK = """
import sys, time
from edgeforge.cli.commands import export
from edgeforge.cli.main import main
from edgeforge.worker import client

def never(*_):
    with client._Process():
        print("ready", flush=True)
        time.sleep(600)

client.COMMAND = (sys.executable, "-c", "import time; time.sleep(600)")
export.made = never
main()
"""


def test_a_program_that_is_told_to_end_leaves_nothing_behind(tmp_path: Path) -> None:
    """`timeout` and `docker stop` send SIGTERM. The second one gives ten seconds, and a busy engine can need more."""
    temporary, store = tmp_path / "temporary", tmp_path / "store"
    temporary.mkdir()
    given = os.environ | {"TMPDIR": str(temporary), "EDGEFORGE_STORE": str(store)}
    order = (sys.executable, "-c", STUCK, "export", str(SPEC), "int8", str(tmp_path / "new"))
    with subprocess.Popen(order, env=given, stdout=subprocess.PIPE, text=True) as process:
        assert process.stdout is not None
        assert process.stdout.readline() == "ready\n"
        assert len([*temporary.iterdir(), *store.iterdir()]) == 2
        for _ in range(2):  # as `timeout` does: one to the program, and one to its group
            process.terminate()
        assert process.wait(timeout=30) == 128 + signal.SIGTERM
    assert [*temporary.iterdir(), *store.iterdir()] == []
