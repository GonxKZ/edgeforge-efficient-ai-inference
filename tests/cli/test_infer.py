"""edgeforge infer: a file of examples from anybody, and any engine."""

import pickle
from collections.abc import Callable, Mapping
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZIP_LZMA, ZipFile

import numpy as np
import pytest
import typer

from edgeforge import registry
from edgeforge.cli.commands.infer import fitting, option
from edgeforge.cli.main import FAILED
from edgeforge.contracts.arrays import Tensor
from edgeforge.contracts.artifact import Artifact, Checkpoint, GraphInfo, TensorSpec
from edgeforge.contracts.compression import RecipeRequest
from edgeforge.contracts.precision import Precision
from edgeforge.store.files import copy, record

Order = Callable[..., Any]


@pytest.fixture
def plain(untrained: Checkpoint, tmp_path: Path) -> Artifact:
    family = registry.family("synthetic")
    asked = RecipeRequest("fp32", family, untrained, Precision(), None, {}, {}, tmp_path / "plain")
    return copy(registry.recipe("onnx_float").build(asked), tmp_path / "exported")


@pytest.fixture
def images(tmp_path: Path) -> Path:
    path = tmp_path / "images.npz"
    np.savez(path, image=np.random.default_rng(0).random((3, 1, 16, 16), dtype=np.float32))
    return path


def test_the_answers_go_to_the_file_that_was_asked(
    edgeforge: Order, plain: Artifact, images: Path, tmp_path: Path
) -> None:
    for name in ("one.npz", "without-extension"):
        shown = edgeforge("infer", plain.root, images, tmp_path / name, "--threads", 2, "--option", "optimization=none")
        assert (shown.code, shown.out) == (0, "logits: float32[3, 4]\n"), shown.err
        with np.load(tmp_path / name, allow_pickle=False) as stored:
            assert list(stored) == ["logits"]
            assert np.isfinite(stored["logits"]).all()


@pytest.mark.usefixtures("fake_engines")
def test_an_engine_that_compiles_does_it_first(edgeforge: Order, plain: Artifact, images: Path, tmp_path: Path) -> None:
    shown = edgeforge("infer", plain.root, images, tmp_path / "answers.npz", "--engine", "compiled")
    assert shown.code == 0, shown.err
    assert sorted(path.name for path in plain.root.iterdir()) == ["main.onnx", "manifest.json", "reference.npz"]


class Hostile:
    def __reduce__(self) -> tuple[Callable[..., object], tuple[str]]:
        return Path.touch, (Path("it-ran"),)  # pyright: ignore[reportReturnType]


def asks_for_a_password(path: Path) -> None:
    np.savez(path, image=np.zeros(4))
    content = bytearray(path.read_bytes())
    for flags in (6, content.index(b"PK\1\2") + 8):  # of the file, and of its entry in the list at the end
        content[flags] |= 1
    path.write_bytes(content)


def announces(path: Path, shape: tuple[int, ...]) -> None:
    header = BytesIO()
    np.lib.format.write_array_header_1_0(header, {"descr": "<f4", "fortran_order": False, "shape": shape})
    with ZipFile(path, "w") as archive:
        archive.writestr("image.npy", header.getvalue())


def changed(path: Path, method: int, position: int) -> None:
    """One byte of the compressed data, which start after a header of thirty bytes, the name and what is extra."""
    with ZipFile(path, "w", method) as archive:
        archive.writestr("image.npy", bytes(9000))
    content = bytearray(path.read_bytes())
    content[30 + len("image.npy") + position] = 0xFF
    path.write_bytes(content)


def test_a_file_from_anybody_is_checked(
    edgeforge: Order, plain: Artifact, images: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    good = np.zeros((2, 1, 16, 16), np.float32)
    contents: Mapping[str, tuple[Callable[[Path], object], str]] = {
        "objects": (lambda p: np.savez(p, image=np.array([Hostile()], object)), "allow_pickle=False"),
        "pickle": (lambda p: p.write_bytes(pickle.dumps(Hostile())), "cannot be read"),
        "empty": (lambda p: p.write_bytes(b""), "cannot be read"),
        "cut": (lambda p: p.write_bytes(images.read_bytes()[:300]), "cannot be read"),
        "password": (asks_for_a_password, "password required"),
        "93 TiB": (lambda p: announces(p, (10**11, 1, 16, 16)), "cannot be read"),
        "zlib": (lambda p: changed(p, ZIP_DEFLATED, 0), "cannot be read"),
        "lzma": (lambda p: changed(p, ZIP_LZMA, 4), "cannot be read"),
        "single": (lambda p: np.save(p.open("wb"), good), "a single array without a name"),
        "name": (lambda p: np.savez(p, picture=good), "the graph reads image, and the file has picture"),
        "type": (lambda p: np.savez(p, image=good.astype(np.float64)), "must be float32[batch, 1, 16, 16]"),
        "shape": (lambda p: np.savez(p, image=good[..., :8]), "not float32[2, 1, 16, 8]"),
        "rank": (lambda p: np.savez(p, image=good[0]), "not float32[1, 16, 16]"),
    }
    for name, (write, reason) in contents.items():
        path = tmp_path / f"{name}.npz"
        write(path)
        shown = edgeforge("infer", plain.root, path, tmp_path / "answers.npz")
        assert (shown.code, shown.out) == (FAILED, ""), name
        assert reason in " ".join(shown.err.split()), name
        assert "Traceback" not in shown.err
    assert not (tmp_path / "it-ran").exists()
    assert not (tmp_path / "answers.npz").exists()


@pytest.mark.parametrize("size", [0, 900])
def test_a_model_that_the_engine_cannot_open_is_told_without_a_traceback(
    edgeforge: Order, plain: Artifact, images: Path, tmp_path: Path, size: int
) -> None:
    """Whoever writes the model also writes the manifest, so the hashes are right."""
    with (plain.root / "main.onnx").open("rb+") as stream:
        stream.truncate(size)
    files = tuple(record(plain.root, file.path) for file in plain.files)
    folder = copy(replace(plain, files=files), tmp_path / "hostile").root
    shown = edgeforge("infer", folder, images, tmp_path / "answers.npz")
    assert (shown.code, shown.out, "Traceback" in shown.err) == (FAILED, "", False)
    assert "onnxruntime cannot run this file" in shown.err


def test_a_changed_artifact_is_not_opened(edgeforge: Order, plain: Artifact, images: Path, tmp_path: Path) -> None:
    with (plain.root / "main.onnx").open("ab") as stream:
        stream.write(b"\0")
    shown = edgeforge("infer", plain.root, images, tmp_path / "answers.npz")
    assert shown.code == FAILED
    assert "main.onnx does not match its hash" in shown.err


def test_an_order_that_cannot_be_met_says_why(edgeforge: Order, plain: Artifact, images: Path, tmp_path: Path) -> None:
    for extra, reason in (
        (("--graph", "decode"), "'decode' is not one of its graphs: main"),
        (("--engine", "abacus"), "'abacus' is not one of the engines"),
        (("--option", "optimization"), "'optimization' is not name=value"),
        (("--option", "optimization=most"), "optimization"),
        (("--option", "speed=9"), "speed"),
        (("--device", "cuda"), "onnxruntime refuses this file"),
    ):
        shown = edgeforge("infer", plain.root, images, tmp_path / "answers.npz", *extra)
        assert (shown.code, shown.out) == (FAILED, ""), extra
        assert reason in " ".join(shown.err.split()), extra
        assert "Traceback" not in shown.err
    for place, reason in (
        (tmp_path / "no/such/folder", "there is no folder"),
        (plain.root, "only has what its manifest names"),  # and with one file more it would not be opened again
    ):
        shown = edgeforge("infer", plain.root, images, place / "answers.npz")
        assert (shown.code, "Traceback" in shown.err) == (FAILED, False)
        assert reason in " ".join(shown.err.split())
    assert edgeforge("infer", plain.root, images, tmp_path / "answers.npz").code == 0


def test_an_option_keeps_its_type() -> None:
    found = dict(option(text) for text in ("a=1", "b=true", "c=all", "d=x=y", 'e="1"', "f="))
    assert found == {"a": 1, "b": True, "c": "all", "d": "x=y", "e": "1", "f": ""}


def test_free_axes_with_the_same_name_have_the_same_size() -> None:
    specs = tuple(TensorSpec(name, "int64", ("batch", "length")) for name in ("words", "mask"))
    graph = GraphInfo("main.onnx", specs, (TensorSpec("logits", "float32", ("batch", 4)),))

    def arrays(words: tuple[int, int], mask: tuple[int, int]) -> dict[str, Tensor]:
        return {"words": np.zeros(words, np.int64), "mask": np.zeros(mask, np.int64)}

    assert set(fitting(arrays((2, 7), (2, 7)), graph)) == {"words", "mask"}
    stored = {
        **{f"input.{name}": value for name, value in arrays((2, 7), (2, 7)).items()},
        "output.logits": np.zeros(1),
    }
    assert set(fitting(stored, graph)) == {"words", "mask"}
    with pytest.raises(typer.BadParameter, match=r"'mask' must be int64\[batch, length\], not int64\[2, 8\]"):
        fitting(arrays((2, 7), (2, 8)), graph)
