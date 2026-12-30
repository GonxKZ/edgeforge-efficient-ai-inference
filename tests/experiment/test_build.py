"""What is made again and what the store already has."""

from collections.abc import Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from onnx import StringStringEntryProto

from edgeforge import registry
from edgeforge.contracts.arrays import Json
from edgeforge.contracts.artifact import Artifact, Checkpoint, Step
from edgeforge.contracts.compression import RecipeRequest, TransformRequest, TransformResult
from edgeforge.contracts.experiment import ExperimentSpec
from edgeforge.contracts.family import Network
from edgeforge.contracts.plugin import PluginKind, PluginSpec
from edgeforge.contracts.precision import DType, Precision
from edgeforge.contracts.training import Budget
from edgeforge.contracts.variant import CalibrationSpec, VariantSpec
from edgeforge.experiment import build
from edgeforge.experiment.build import Bench, Refused, made
from edgeforge.recipes.onnx_float.recipe import OnnxFloat
from edgeforge.recipes.onnx_static.recipe import OnnxStatic
from edgeforge.serde import Unreadable
from edgeforge.store.files import CorruptFile, record
from edgeforge.training import loop
from edgeforge.transforms.magnitude.transform import Magnitude


@pytest.fixture
def bench(tmp_path: Path) -> Iterator[Bench]:
    store = tmp_path / "models"
    store.mkdir()
    with TemporaryDirectory(dir=store) as workdir:
        yield Bench(store, Path(workdir), training=tmp_path / "training")


@pytest.fixture
def trained(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """What is trained, with three steps instead of the real ones."""
    done: list[str] = []
    real, network = loop.fit, type(registry.family("synthetic").network())
    budget = network.budget

    def short(self: Network, preset: str) -> Budget:
        return replace(budget(self, preset), steps=3)

    def fit(*arguments: object, **options: object) -> object:
        done.append("technique" if options.get("hooks") else "plain")
        return real(*arguments, **options)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(loop, "fit", fit)
    monkeypatch.setattr("edgeforge.transforms.magnitude.transform.fit", fit)
    monkeypatch.setattr(network, "budget", short)
    return done


def pruned(plain: VariantSpec, **parameters: Json) -> VariantSpec:
    return replace(plain, name="pruned", transforms=(Step("magnitude", {"zeros": 0.5, **parameters}),))


def test_nothing_is_made_twice(bench: Bench, trained: list[str], spec: ExperimentSpec) -> None:
    plain, int8 = spec.variants
    first = made(bench, pruned(plain), 0)
    assert trained == ["plain", "technique", "plain"]  # the original, the technique and its control
    assert made(bench, pruned(plain), 0) == first
    stacked, controls = made(bench, replace(int8, transforms=pruned(plain).transforms), 0)
    assert trained == ["plain", "technique", "plain"]  # another recipe, or other calibration, trains nothing
    assert stacked.quantized
    assert controls[1] == first[1][0]
    made(bench, pruned(plain), 1)
    assert len(trained) == 6


def test_a_control_that_somebody_deleted_is_made_again(bench: Bench, trained: list[str], spec: ExperimentSpec) -> None:
    variant = pruned(spec.variants[0])
    _, (control,) = made(bench, variant, 0)
    checkpoint = bench.store / control.provenance.parents[0]
    checkpoint.rename(bench.workdir / "deleted")
    _, again = made(bench, variant, 0)
    assert [c.sha256 for c in again] == [control.sha256]
    assert checkpoint.exists()


def test_raising_a_revision_makes_it_again(
    bench: Bench, trained: list[str], spec: ExperimentSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    variant, real = pruned(spec.variants[0]), registry.catalogue
    made(bench, variant, 0)
    for raised, repeated in (
        (PluginKind.TRANSFORM, ["technique"]),
        (PluginKind.FAMILY, ["plain", "technique", "plain"]),
    ):
        trained.clear()

        def catalogue(kind: PluginKind, raised: PluginKind = raised) -> dict[str, PluginSpec]:
            return {n: replace(card, revision=2 if kind is raised else 1) for n, card in real(kind).items()}

        monkeypatch.setattr(registry, "catalogue", catalogue)
        made(bench, variant, 0)
        assert trained == repeated


def test_a_file_is_made_again_when_the_one_it_comes_from_changes(
    bench: Bench, spec: ExperimentSpec, trained: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whoever changes the recipe in floating point does not have to know who starts from its file."""
    bases: list[Artifact | None] = []
    static, plain, cards = OnnxStatic.build, OnnxFloat.build, registry.catalogue

    def noted(self: OnnxStatic, request: RecipeRequest) -> Artifact:
        bases.append(request.base)
        return static(self, request)

    def changed(self: OnnxFloat, request: RecipeRequest) -> Artifact:
        built = plain(self, request)
        with (built.root / "main.onnx").open("ab") as stream:
            stream.write(StringStringEntryProto(key="k", value="v").SerializeToString())
        return replace(built, files=tuple(record(built.root, file.path) for file in built.files))

    def catalogue(kind: PluginKind) -> dict[str, PluginSpec]:
        return {n: replace(card, revision=2 if n == "onnx_float" else 1) for n, card in cards(kind).items()}

    monkeypatch.setattr(OnnxStatic, "build", noted)
    for _ in range(2):
        made(bench, spec.variants[1], 0)
    assert len(bases) == 1
    monkeypatch.setattr(OnnxFloat, "build", changed)
    monkeypatch.setattr(registry, "catalogue", catalogue)
    made(bench, spec.variants[1], 0)
    assert len({base.sha256 for base in bases if base is not None}) == 2


def test_only_a_technique_that_calibrates_sees_the_calibration(
    bench: Bench, trained: list[str], spec: ExperimentSpec, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[CalibrationSpec | None] = []
    real = Magnitude.apply

    def apply(self: Magnitude, request: TransformRequest) -> TransformResult:
        seen.append(request.calibration)
        return real(self, request)

    monkeypatch.setattr(Magnitude, "apply", apply)
    variant = replace(pruned(spec.variants[1]), calibration=CalibrationSpec(size=8))
    made(bench, variant, 0)
    monkeypatch.setattr(Magnitude, "calibrates", True)
    made(bench, variant, 0)
    made(bench, replace(variant, calibration=CalibrationSpec(size=9)), 0)
    assert seen == [None, CalibrationSpec(size=8), CalibrationSpec(size=9)]


def test_two_steps_of_the_same_technique_leave_two_records(
    bench: Bench, trained: list[str], spec: ExperimentSpec
) -> None:
    steps = tuple(Step("magnitude", {"zeros": zeros}) for zeros in (0.5, 0.8))
    built, controls = made(bench, replace(spec.variants[0], name="twice", transforms=steps), 0)
    assert bench.training is not None
    names = {path.stem.partition("-")[0]: path for path in bench.training.iterdir()}
    assert {"tiny", "twice", "control"} == set(names)
    assert {path.stem for path in bench.training.glob("twice-*")} == {"twice-s0-1-magnitude", "twice-s0-2-magnitude"}
    assert len(controls) == 1  # that of the second step, which starts where the first one ended
    assert controls[0].sha256 != built.sha256


@pytest.mark.parametrize(
    ("change", "error", "message"),
    [
        ({"precision": Precision(DType.INT8, DType.INT8)}, Refused, "onnx_float: "),
        ({"transforms": (Step("magnitude", {"zeros": 3}),)}, Refused, "magnitude: .*between 0 and 1"),
        ({"transforms": (Step("magnitude", {"zeros": 0.5, "budget": 3}),)}, Refused, "'budget' is a table"),
        ({"transforms": (Step("magnitude", {"zeros": 0.5, "budget": {"stps": 3}}),)}, Unreadable, "stps"),
        ({"artifact": "0" * 63}, ValueError, "is not a SHA-256"),
        ({"artifact": "0" * 64}, FileNotFoundError, "manifest.json"),
    ],
)
def test_what_is_refused_trains_nothing(
    bench: Bench,
    trained: list[str],
    spec: ExperimentSpec,
    change: Mapping[str, object],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        made(bench, replace(spec.variants[0], **change), 0)  # pyright: ignore[reportArgumentType]
    assert trained == []


def test_a_file_of_another_family_is_refused(bench: Bench, trained: list[str], spec: ExperimentSpec) -> None:
    plain, _ = spec.variants
    artifact, _ = made(bench, plain, 0)
    assert made(bench, replace(plain, artifact=artifact.sha256), 0) == (artifact, ())
    with pytest.raises(Refused, match="a model of 'synthetic', not of 'synthetic_text'"):
        made(bench, replace(plain, family="synthetic_text", preset="tiny-text", artifact=artifact.sha256), 0)


def test_a_stored_file_that_somebody_touched_is_not_used(
    bench: Bench, trained: list[str], spec: ExperimentSpec
) -> None:
    plain, _ = spec.variants
    artifact, _ = made(bench, plain, 0)
    with (artifact.root / "main.onnx").open("ab") as stream:
        stream.write(b"\0")
    with pytest.raises(CorruptFile, match=r"main\.onnx does not match its hash; delete .* to build it again"):
        made(bench, plain, 0)


def test_downloaded_weights_are_not_trained(
    bench: Bench, trained: list[str], spec: ExperimentSpec, untrained: Checkpoint, monkeypatch: pytest.MonkeyPatch
) -> None:
    def pretrained(self: Network, preset: str, folder: Path) -> Checkpoint:
        return untrained

    monkeypatch.setattr(type(registry.family("synthetic").network()), "pretrained", pretrained)
    assert build.original(bench, "synthetic", "tiny", 0).sha256 == untrained.sha256
    assert trained == []
    assert bench.training is not None
    assert not bench.training.exists()
