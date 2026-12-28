"""Names in the store: they must hold for everything that changes what a file means."""

from dataclasses import replace
from pathlib import Path

import pytest

from edgeforge import serde
from edgeforge.contracts.artifact import (
    Artifact,
    Checkpoint,
    FileRecord,
    GraphInfo,
    LayerInfo,
    LayerKind,
    ModelIdentity,
    Provenance,
    Step,
)
from edgeforge.contracts.precision import DType, Precision

NOWHERE = Provenance((), "unknown", False, "", (0,), {}, (), {}, {}, "2026-12-28T00:00:00Z", 1.0)
LAYER = LayerInfo("head", LayerKind.LINEAR, "head.weight", "x", "y", (4, 2), 0, macs=8, nonzero=8)
CHECKPOINT = Checkpoint(
    family="synthetic",
    preset="tiny",
    identity=ModelIdentity.SAME,
    root=Path(),
    files=(FileRecord("weights.safetensors", 3, "a" * 64),),
    transforms=(),
    provenance=NOWHERE,
)
ARTIFACT = Artifact(
    variant="fp32",
    family="synthetic",
    format="onnx",
    identity=ModelIdentity.SAME,
    root=Path(),
    model_files=("main.onnx",),
    files=(FileRecord("main.onnx", 3, "a" * 64), FileRecord("reference.npz", 5, "b" * 64)),
    graphs={"main": GraphInfo("main.onnx", (), ())},
    declared=Precision(),
    layers=(LAYER,),
    quantized=(),
    skipped={},
    portable=True,
    provenance=NOWHERE,
)


def test_the_name_does_not_depend_on_who_built_it_or_when() -> None:
    later = replace(NOWHERE, started_at="2027-01-01T00:00:00Z", duration_s=9.0)
    again = replace(ARTIFACT, variant="another", root=Path("elsewhere"), files=ARTIFACT.files[::-1], provenance=later)
    assert again.sha256 == ARTIFACT.sha256
    assert replace(CHECKPOINT, root=Path("elsewhere"), provenance=later).sha256 == CHECKPOINT.sha256


@pytest.mark.parametrize(
    "change",
    [
        {"files": (FileRecord("main.onnx", 3, "c" * 64), ARTIFACT.files[1])},
        {"declared": Precision(compute=DType.BF16)},
        {"identity": ModelIdentity.DIFFERENT},
        {"skipped": {"head": "exception of the variant"}},
        {"quantized": ("head",)},
        {"layers": (replace(LAYER, nonzero=4),)},
        {"portable": False},
    ],
    ids=lambda change: next(iter(change)),
)
def test_the_name_depends_on_everything_that_changes_what_the_file_means(change: dict[str, object]) -> None:
    assert replace(ARTIFACT, **change).sha256 != ARTIFACT.sha256


def test_a_checkpoint_is_named_after_its_steps_too() -> None:
    steps = (Step("magnitude", {"zeros": 0.8}),)
    assert replace(CHECKPOINT, transforms=steps).sha256 != CHECKPOINT.sha256
    assert replace(CHECKPOINT, identity=ModelIdentity.DIFFERENT).sha256 != CHECKPOINT.sha256


@pytest.mark.parametrize("item", [ARTIFACT, replace(CHECKPOINT, transforms=(Step("x", {"a": 1.0, "b": [1, 2]}),))])
def test_the_name_survives_being_written_and_read(item: Artifact | Checkpoint) -> None:
    assert serde.loads(type(item), serde.dumps(item)).sha256 == item.sha256


@pytest.mark.parametrize("path", ["/etc/passwd", "../other/main.onnx", "a/../../b", ""])
def test_a_file_cannot_leave_its_folder(path: str) -> None:
    with pytest.raises(ValueError, match="leaves its folder"):
        FileRecord(path, 1, "a" * 64)


def test_every_file_that_somebody_opens_has_its_hash() -> None:
    with pytest.raises(ValueError, match=r"no hash for weights\.bin"):
        replace(ARTIFACT, model_files=("main.onnx", "weights.bin"))
    with pytest.raises(ValueError, match=r"no hash for other\.onnx"):
        replace(ARTIFACT, graphs={"main": GraphInfo("other.onnx", (), ())})


def test_the_published_size_leaves_out_what_only_serves_to_check() -> None:
    assert (ARTIFACT.size_bytes, ARTIFACT.macs) == (3, 8)
