"""edgeforge export: what it leaves in the folder, and what it does not touch."""

import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from edgeforge.cli.main import FAILED
from edgeforge.experiment import build
from edgeforge.settings import Folders
from edgeforge.store.files import open_artifact

SPEC = Path(__file__).parents[2] / "configs/experiments/synthetic.toml"
Order = Callable[..., Any]


def test_the_folder_is_complete_and_says_how_to_use_it(edgeforge: Order, shared: Folders, tmp_path: Path) -> None:
    folder = tmp_path / "a/new/folder"
    shown = edgeforge("export", SPEC, "int8", folder)
    assert shown.code == 0, shown.err
    assert {path.name for path in folder.iterdir()} == {
        "main.onnx",
        "manifest.json",
        "quantization.npz",
        "reference.npz",
    }
    assert "3 of 3 layers quantized" in shown.out
    assert f"edgeforge infer {folder} {folder}/reference.npz answers.npz" in shown.out
    assert open_artifact(folder).variant == "int8"
    assert [path.name for path in folder.parent.iterdir()] == ["folder"]


def test_what_is_wrong_is_known_before_building(
    edgeforge: Order, folders: Folders, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(*_: object) -> None:
        raise AssertionError("it started to build")

    monkeypatch.setattr(build, "original", never)
    kept = tmp_path / "kept"
    kept.mkdir()
    (kept / "mine.txt").write_text("do not delete", encoding="utf-8")
    wrong = tmp_path / "wrong.toml"
    text = SPEC.read_text(encoding="utf-8")
    wrong.write_text(text.replace('compute = "int8"', 'compute = "bf16"'), encoding="utf-8")
    typo = tmp_path / "typo.toml"
    typo.write_text(text.replace('"onnx_static"', '"onnx_statik"'), encoding="utf-8")
    for order, reason in (
        ((SPEC, "int9", tmp_path / "new"), "'int9' is not one of: fp32, int8"),
        ((SPEC, "int8", kept), "is not empty"),
        ((SPEC, "int8", kept / "mine.txt"), "is not empty"),
        ((wrong, "int8", tmp_path / "new"), "onnx_static: this recipe only writes static INT8"),
        ((typo, "int8", tmp_path / "new"), "'onnx_statik' is not one of the recipes"),
    ):
        shown = edgeforge("export", *order)
        assert (shown.code, shown.out) == (FAILED, "")
        assert reason in " ".join(shown.err.split())
        assert "Traceback" not in shown.err
    assert [path.name for path in kept.iterdir()] == ["mine.txt"]
    assert not (tmp_path / "new").exists()
    assert not list(folders.store.glob("work-*"))


def test_a_folder_that_cannot_be_replaced_is_refused_before_building(
    edgeforge: Order, folders: Folders, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The artifact takes its place at the end. If it were the working one, the terminal would be left in no folder."""
    here, link, lost, disk, closed = (tmp_path / name for name in ("here", "link", "lost", "disk", "closed"))

    def mounted(folder: Path) -> bool:
        return folder == disk

    here.mkdir()
    disk.mkdir()
    closed.mkdir(mode=0o500)
    link.symlink_to(disk)
    lost.symlink_to(tmp_path / "nowhere")
    monkeypatch.chdir(here)
    monkeypatch.setattr(Path, "is_mount", mounted)
    unwritable = (SPEC / "new", closed / "deep/new") if os.geteuid() else (SPEC / "new",)  # root can write anywhere
    for folder, reason in (
        *((known, "cannot be replaced: name a new one") for known in (".", here, link, lost, disk)),
        *((known, "nothing can be written in") for known in unwritable),
    ):
        shown = edgeforge("export", SPEC, "int8", folder)
        assert (shown.code, shown.out) == (FAILED, ""), folder
        assert reason in " ".join(shown.err.split()), folder
    assert not folders.store.exists()
