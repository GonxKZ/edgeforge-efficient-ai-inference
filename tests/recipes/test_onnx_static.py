"""Static INT8: what it asks for, what it refuses and what the file answers."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
import pytest

from edgeforge import serde
from edgeforge.contracts.arrays import Json
from edgeforge.contracts.artifact import Artifact, Checkpoint
from edgeforge.contracts.compression import RecipeRequest
from edgeforge.contracts.precision import Activations, DType, Granularity, Precision
from edgeforge.contracts.variant import CalibrationSpec
from edgeforge.ort import Native
from edgeforge.quantize.params import load_params, save_params
from edgeforge.recipes.onnx_static.recipe import TRAINED, WRITTEN
from edgeforge.registry import family, recipe
from edgeforge.store import weights
from edgeforge.store.files import record

CALIBRATION = CalibrationSpec(size=32)


def asked(checkpoint: Checkpoint, folder: Path, **changes: object) -> RecipeRequest:
    request = RecipeRequest("int8", family(checkpoint.family), checkpoint, WRITTEN, CALIBRATION, {}, {}, folder)
    return replace(request, **changes)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Checkpoint:
    folder = tmp_path_factory.mktemp("static") / "weights"
    return weights.save(family("synthetic").network().build("tiny", seed=1), "synthetic", "tiny", folder)


@pytest.fixture(scope="module")
def plain(checkpoint: Checkpoint, tmp_path_factory: pytest.TempPathFactory) -> Artifact:
    folder = tmp_path_factory.mktemp("static") / "plain"
    return recipe("onnx_float").build(asked(checkpoint, folder, precision=Precision(), calibration=None))


def decibels(artifact: Artifact, answer: str, *, optimize: bool = True) -> float:
    """Compare the file with one of the two answers that it carries."""
    with np.load(artifact.root / "reference.npz", allow_pickle=False) as stored:
        right = np.asarray(stored[f"{answer}.logits"], np.float64)
        got = Native(artifact.root / "main.onnx", optimize=optimize).run({"image": stored["input.image"]})["logits"]
    noise = float(((right - np.asarray(got, np.float64)) ** 2).sum())
    return 10 * float(np.log10((right**2).sum() / noise)) if noise else float("inf")  # equal on some processors


def test_the_file_answers_what_the_simulator_says(checkpoint: Checkpoint, plain: Artifact, tmp_path: Path) -> None:
    for dialect in ("inputs", "inputs_and_outputs"):
        request = asked(checkpoint, tmp_path / dialect, base=plain, parameters={"dialect": dialect})
        built = recipe("onnx_static").build(request)
        assert decibels(built, "expected", optimize=False) > 45
        assert 25 < decibels(built, "output") < 60  # quantizing costs something: if not, nothing was quantized
    assert decibels(built, "expected") > 35


def test_a_layer_can_be_left_in_floating_point(checkpoint: Checkpoint, plain: Artifact, tmp_path: Path) -> None:
    request = asked(checkpoint, tmp_path / "x", base=plain, exceptions={"head": Precision()})
    built = recipe("onnx_static").build(request)
    assert built.quantized == ("stem.0", "body.0")
    assert built.skipped == {"head": "exception of the variant"}
    assert "head.weight" in {t.name for t in onnx.load(built.root / "main.onnx").graph.initializer}
    assert decibels(built, "expected", optimize=False) > 45


def test_the_scales_of_the_training_are_used_as_they_are(
    checkpoint: Checkpoint, plain: Artifact, tmp_path: Path
) -> None:
    """QAT leaves them in the checkpoint: calibrating again would throw away what was learned."""
    built = recipe("onnx_static").build(asked(checkpoint, tmp_path / "calibrated", base=plain))
    scales = {k: replace(p, scale=p.scale * 2) for k, p in load_params(built.root / TRAINED).items()}
    learned = {key: scale for key, scale in scales.items() if not key.startswith("body")}
    save_params(checkpoint.root / TRAINED, learned)
    trained = replace(checkpoint, files=(*checkpoint.files, record(checkpoint.root, TRAINED)))
    again = recipe("onnx_static").build(asked(trained, tmp_path / "trained", base=plain))
    found = load_params(again.root / TRAINED)
    assert found.keys() == learned.keys()
    assert np.array_equal(found["head.input"].scale, learned["head.input"].scale)
    assert again.quantized == ("stem.0", "head")
    assert again.skipped == {"body.0": "the checkpoint brings no scale for it"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"parameters": {"dialct": "inputs"}}, "dialct"),
        ({"parameters": {"activations": "int4"}}, "activations"),
        ({"exceptions": {"hed": Precision()}}, "'hed' is not one of the layers with weights: stem.0, body.0, head"),
        ({"exceptions": {"head": Precision(compute=DType.BF16)}}, "in no other type"),
        ({"calibration": CalibrationSpec(size=32, criterion="mse")}, "not 'mse'"),
        ({"calibration": CalibrationSpec(size=32, strategy="first")}, "not 'first'"),
    ],
)
def test_what_it_would_not_do_is_an_error(
    checkpoint: Checkpoint, plain: Artifact, tmp_path: Path, change: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        recipe("onnx_static").build(asked(checkpoint, tmp_path / "x", base=plain, **change))


@pytest.mark.parametrize(
    "precision",
    [
        Precision(),
        replace(WRITTEN, granularity=Granularity("tensor")),
        replace(WRITTEN, activations=Activations.DYNAMIC),
        replace(WRITTEN, weights=DType.INT4),
        replace(WRITTEN, symmetric=False),
    ],
)
def test_it_refuses_any_other_precision(precision: Precision) -> None:
    info = family("synthetic").info
    assert recipe("onnx_static").refuses(info, WRITTEN) is None
    assert recipe("onnx_static").refuses(info, precision)


def test_the_floating_point_file_has_nothing_to_choose(checkpoint: Checkpoint, tmp_path: Path) -> None:
    changes: list[dict[str, Json]] = [{"parameters": {"opset": 21}}]
    for change in (*changes, {"exceptions": {"head": Precision()}}, {"calibration": CALIBRATION}):
        request = replace(asked(checkpoint, tmp_path / "x", precision=Precision(), calibration=None), **change)
        with pytest.raises(ValueError, match="nothing to choose"):
            recipe("onnx_float").build(request)
    info = family("synthetic").info
    assert recipe("onnx_float").refuses(info, Precision(compute=DType.BF16)) is None
    assert recipe("onnx_float").refuses(info, Precision(compute=DType.INT8))


def test_an_artifact_comes_back_from_its_manifest(plain: Artifact) -> None:
    assert serde.loads(Artifact, serde.dumps(plain)) == plain
