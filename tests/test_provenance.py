"""Enough to repeat a result, and nothing about whose computer it was."""

import getpass
import subprocess
import sys
import time
from pathlib import Path

import pytest

from edgeforge import provenance, serde


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The folder of a person with a name that is easy to look for, and inside it the one where the order is given."""
    folder = tmp_path / "ada lovelace"
    (folder / "project").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(folder))
    monkeypatch.chdir(folder / "project")
    return folder


@pytest.mark.parametrize(
    ("given", "shown"),
    [
        ("compare", "compare"),
        ("{home}/project/configs/a.toml", "configs/a.toml"),
        ("../secret plans/b.toml", "b.toml"),
        ("--out={home}/c", "--out=c"),
        ("seeds=1/2", "seeds=1/2"),
        ("--out=/media/lovelace/a=b", "--out=a=b"),
        ("file://{home}/models/main.onnx", "main.onnx"),
        ("https://example.org/a/b.bin", "https://example.org/a/b.bin"),
    ],
)
def test_a_command_keeps_its_paths_only_inside_the_working_folder(
    home: Path, monkeypatch: pytest.MonkeyPatch, given: str, shown: str
) -> None:
    monkeypatch.setattr(sys, "argv", ["/usr/bin/edgeforge", given.format(home=home)])
    assert provenance.stamp(started=time.time()).command == ("edgeforge", shown)


def test_an_order_from_the_root_of_the_disk_does_not_tell_whose_it_is(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir("/")
    monkeypatch.setattr(sys, "argv", ["edgeforge", f"{home}/a.toml", str(home / "b.toml").removeprefix("/")])
    assert provenance.stamp(started=time.time()).command == ("edgeforge", "a.toml", "b.toml")


@pytest.mark.parametrize(
    ("message", "shown"),
    [
        ("cannot open {home}/project/store/ab/main.onnx", "cannot open ./store/ab/main.onnx"),
        ("cannot open {home}/project-2/main.onnx", "cannot open main.onnx"),
        ("File '/opt/venv/lib/torch/onnx.py', line 3", "File 'onnx.py', line 3"),
        ("read https://example.org/a/b.bin and/or stop", "read https://example.org/a/b.bin and/or stop"),
        ("file://{home}/models/main.onnx", "main.onnx"),
        ("file:///home/ada/models/main.onnx", "main.onnx"),
        ("open file://localhost/home/ada/main.onnx failed", "open main.onnx failed"),
        ("sqlite:////home/ada/main.db", "sqlite:main.db"),
        ("//home//ada/main.onnx", "main.onnx"),
        ("/media/ada/Disco externo/modelos/main.onnx", "main.onnx"),
        ("'/media/ada/Ada's disk/a (1)/b.py', line 3", "'b.py', line 3"),
        ("/media/ada/a b/main.onnx, because the input/output differ", "main.onnx, because the input/output differ"),
        ("copy /media/ada/a b/x to {home}/c/y", "copy x to y"),
    ],
)
def test_a_message_does_not_tell_where_things_are(home: Path, message: str, shown: str) -> None:
    assert provenance.public(message.format(home=home)) == shown


def test_a_stamp_has_nothing_personal(home: Path) -> None:
    stamp = provenance.stamp(started=time.time(), seeds=(3,), parents=("a",), data={"d": "b"}, config_sha256="c")
    text = serde.dumps(stamp).decode()
    assert "lovelace" not in text
    assert str(home) not in text
    assert Path.home().name not in text
    assert stamp.versions["edgeforge"]
    assert set(stamp.hardware) >= {"processor", "memory_gb", "system"}
    assert (stamp.seeds, stamp.parents, dict(stamp.data), stamp.config_sha256) == ((3,), ("a",), {"d": "b"}, "c")


def test_the_commit_is_the_one_of_this_code(home: Path) -> None:
    """Not the one of whatever repository the order is given in."""
    subprocess.run(("git", "init", "--quiet", "."), check=True)
    code = Path(provenance.__file__).parent
    asked = subprocess.run(("git", "-C", code, "rev-parse", "HEAD"), capture_output=True, text=True, check=False)
    assert provenance.stamp(started=time.time()).commit in (asked.stdout.strip(), "unknown")


def test_code_that_no_repository_tracks_has_no_commit(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    subprocess.run(("git", "init", "--quiet", "."), check=True)
    monkeypatch.setattr(provenance, "__file__", str(home / "project" / "provenance.py"))
    stamp = provenance.stamp(started=time.time())
    assert (stamp.commit, stamp.dirty) == ("unknown", False)


def test_the_name_of_the_user_is_not_the_name_of_a_folder_here() -> None:
    assert getpass.getuser() not in provenance.public(str(Path.home() / "x"))
