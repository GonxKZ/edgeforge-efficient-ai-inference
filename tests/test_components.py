"""What every component promises, whoever wrote it. A new folder is tested here without touching this file.

Each card says with `example` how a variant asks for its component. The networks are the first preset of each
family, with the weights of their seed and made-up data: nothing is downloaded.
"""

import getpass
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cache
from itertools import islice
from pathlib import Path

import numpy as np
import pytest

from edgeforge import data, registry, serde
from edgeforge.contracts.arrays import Tensor, TensorMap
from edgeforge.contracts.artifact import Artifact, Checkpoint, ModelIdentity
from edgeforge.contracts.compression import RecipeRequest, TransformRequest
from edgeforge.contracts.engine import Outcome, TraceDisabled, classify
from edgeforge.contracts.family import ModelFamily
from edgeforge.contracts.plugin import PluginKind
from edgeforge.contracts.precision import DType, Precision
from edgeforge.contracts.quality import HoldoutPermit, Split
from edgeforge.contracts.variant import CalibrationSpec, DeviceKind, EngineSpec, VariantSpec
from edgeforge.export.onnx import answers
from edgeforge.settings import Folders
from edgeforge.store import weights
from edgeforge.store.files import keep, open_artifact
from edgeforge.training.loop import fit
from edgeforge.worker.operations.fidelity import compare


def usable(kind: PluginKind) -> list[str]:
    return [name for name, lacks in registry.available(kind).items() if not lacks]


def variant(kind: PluginKind, name: str, family: str) -> VariantSpec:
    preset = next(iter(registry.family(family).info.presets))
    asked = {"name": "example", "family": family, "preset": preset, **registry.card(kind, name).example}
    return serde.rebuild(VariantSpec, asked)


def target(name: str) -> EngineSpec:
    return serde.rebuild(EngineSpec, {"engine": {"name": name}, **registry.card(PluginKind.ENGINE, name).example})


FAMILIES, RECIPES, TRANSFORMS = (usable(kind) for kind in (PluginKind.FAMILY, PluginKind.RECIPE, PluginKind.TRANSFORM))
ENGINES = [
    pytest.param(name, marks=pytest.mark.gpu if target(name).device.kind is DeviceKind.CUDA else ())
    for name in usable(PluginKind.ENGINE)
]


class Workshop:
    """What is built for one component serves the next ones."""

    def __init__(self, folders: Folders) -> None:
        self.folders = folders
        self.checkpoint, self.built = cache(self._checkpoint), cache(self._built)

    def _checkpoint(self, name: str) -> Checkpoint:
        family = registry.family(name)
        preset = next(iter(family.info.presets))
        return weights.save(family.network().build(preset, seed=0), name, preset, self.folders.store / name)

    def _built(self, recipe: str, name: str) -> Artifact:
        """Skip the test if the recipe says that it does not go with the family."""
        asked, family = variant(PluginKind.RECIPE, recipe, name), registry.family(name)
        if reason := registry.recipe(recipe).refuses(family.info, asked.precision):
            pytest.skip(f"{recipe} refuses {name}: {reason}")
        return self.build(asked, family, self.folders.store / f"{recipe}-{name}")

    def build(self, asked: VariantSpec, family: ModelFamily, folder: Path) -> Artifact:
        request = RecipeRequest(
            variant=asked.name,
            family=family,
            checkpoint=self.checkpoint(family.info.name),
            precision=asked.precision,
            calibration=asked.calibration,
            exceptions=asked.exceptions,
            parameters=asked.recipe.parameters,
            workdir=folder,
        )
        return registry.recipe(asked.recipe.name).build(request)


@pytest.fixture(scope="module")
def workshop(tmp_path_factory: pytest.TempPathFactory) -> Workshop:
    root = tmp_path_factory.mktemp("components")
    folders = Folders(root / "data", root / "store", root / "results")
    for name in FAMILIES:
        registry.family(name).write_sample(folders.data)
    return Workshop(folders)


@pytest.fixture(autouse=True)
def sample_data(workshop: Workshop, folders: Folders, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDGEFORGE_DATA", str(workshop.folders.data))


def test_there_is_something_to_test() -> None:
    assert {"synthetic", "synthetic_text"} <= set(FAMILIES)
    assert {"onnx_float", "onnx_static"} <= set(RECIPES)
    assert "magnitude" in TRANSFORMS
    assert "onnxruntime" in usable(PluginKind.ENGINE)


# Families


@pytest.mark.parametrize("name", FAMILIES)
def test_a_family_describes_itself(workshop: Workshop, name: str) -> None:
    info = registry.family(name).info
    assert info.name == name
    assert info.presets
    assert len({suite.name for suite in info.suites}) == len(info.suites) > 0
    assert list(info.lengths) == sorted(info.lengths)
    for dataset in info.datasets:
        assert data.declared(name, dataset, workshop.folders.data).label.startswith("sample:")


@pytest.mark.parametrize("name", FAMILIES)
def test_the_half_that_measures_does_not_load_pytorch(name: str) -> None:
    order = (
        f"import sys; from edgeforge import registry; found = registry.family('{name}'); found.info; "
        f"found.inputs(batch=2, length=None, seed=0); print('torch' in sys.modules)"
    )
    shown = subprocess.run((sys.executable, "-P", "-c", order), capture_output=True, text=True, check=True)
    assert shown.stdout.strip() == "False"


@pytest.mark.parametrize("name", FAMILIES)
def test_the_inputs_of_a_family_fit_its_graphs(workshop: Workshop, name: str) -> None:
    family = registry.family(name)
    sources = family.network().graphs(weights.restore(family, workshop.checkpoint(name)))
    assert sources[0].name == "main"
    for source in sources:
        for length in (None, *family.info.lengths[:1]):
            inputs = family.inputs(graph=source.name, batch=3, length=length, seed=5)
            again = family.inputs(graph=source.name, batch=3, length=length, seed=5)
            assert set(inputs) == {spec.name for spec in source.inputs}
            sizes = {"batch": 3}
            for spec in source.inputs:
                assert inputs[spec.name].dtype == spec.dtype
                assert len(inputs[spec.name].shape) == len(spec.shape)
                for wanted, got in zip(spec.shape, inputs[spec.name].shape, strict=True):
                    assert got == (sizes.setdefault(wanted, got) if isinstance(wanted, str) else wanted), spec.name
                np.testing.assert_array_equal(inputs[spec.name], again[spec.name])
            given = answers(source, inputs)
            assert [given[spec.name].ndim for spec in source.outputs] == [len(spec.shape) for spec in source.outputs]


@pytest.mark.parametrize("name", FAMILIES)
def test_calibration_can_be_repeated(name: str) -> None:
    family = registry.family(name)
    first, again, other = (family.calibration(CalibrationSpec(size=12, draw=draw), batch_size=5) for draw in (0, 0, 1))
    assert len(set(first.indices.tolist())) == 12
    assert [len(next(iter(batch.values()))) for batch in first.batches] == [5, 5, 2]
    assert first.sha256 == again.sha256 != other.sha256


def examples(parts: Sequence[Tensor]) -> set[bytes]:
    """Each example of a batch, with what it has in every input."""
    return {b"".join(part.tobytes() for part in row) for row in zip(*parts, strict=True)}


@pytest.mark.parametrize("name", FAMILIES)
def test_no_example_that_judges_is_used_to_train_or_to_calibrate(workshop: Workshop, name: str) -> None:
    """It would seem to lose less than it does, and nobody would see it."""
    family, judges = registry.family(name), set[bytes]()
    network, permit = family.network(), HoldoutPermit(name, workshop.folders.results / "made-up.json")
    source = network.graphs(weights.restore(family, workshop.checkpoint(name)))[0]

    def predict(inputs: TensorMap) -> TensorMap:
        judges.update(examples([inputs[spec.name] for spec in source.inputs]))
        return answers(source, inputs)

    for suite in family.info.suites:
        for split in (Split.VALIDATION, Split.TEST):
            family.evaluate(suite.name, predict, split, batch_size=64, permit=permit)
    calibration = family.calibration(CalibrationSpec(size=12), batch_size=5).batches
    training = islice(network.training_batches(16, seed=0, device="cpu"), 4)
    learned = [examples([batch[spec.name] for spec in source.inputs]) for batch in calibration]
    learned += [examples([part.numpy() for part in batch.inputs]) for batch in training]
    assert all((judges, *learned))
    assert all(judges.isdisjoint(batch) for batch in learned)


@pytest.mark.parametrize("name", FAMILIES)
def test_both_halves_of_a_family_score_the_same(workshop: Workshop, name: str) -> None:
    family = registry.family(name)
    module, network = weights.restore(family, workshop.checkpoint(name)), family.network()
    source = network.graphs(module)[0]

    def predict(inputs: TensorMap) -> TensorMap:
        return answers(source, inputs)

    for suite in family.info.suites:
        by_engine = family.evaluate(suite.name, predict, Split.VALIDATION, batch_size=7, limit=24)
        by_module = network.evaluate(suite.name, module, Split.VALIDATION, device="cpu", limit=24)
        assert by_engine.suite == by_module.suite == suite
        assert by_engine.data_sha256 == by_module.data_sha256
        assert len(by_engine.example) == 24
        np.testing.assert_array_equal(by_engine.example, by_module.example)
        np.testing.assert_allclose(by_engine.value, by_module.value, rtol=1e-4)
        if len(by_engine.group_names) > 1:
            assert len(np.unique(by_engine.group)) > 1  # the few examples are spread over the groups
        for simple in family.baselines(suite.name, Split.VALIDATION).values():
            assert set(by_engine.example.tolist()) <= set(simple.example.tolist())


@pytest.mark.parametrize("name", FAMILIES)
def test_a_family_does_not_open_the_test_split_without_the_key(workshop: Workshop, name: str) -> None:
    family = registry.family(name)
    module = weights.restore(family, workshop.checkpoint(name))
    suite = family.info.suites[0].name
    ways: list[Callable[[], object]] = [
        lambda: family.evaluate(suite, lambda inputs: inputs, Split.TEST, batch_size=8),
        lambda: family.baselines(suite, Split.TEST),
        lambda: family.network().evaluate(suite, module, Split.TEST, device="cpu"),
    ]
    for way in ways:
        with pytest.raises(PermissionError):
            way()
    with pytest.raises(ValueError, match="'invented'"):
        family.evaluate("invented", lambda inputs: inputs, Split.VALIDATION, batch_size=8)


@pytest.mark.integration
@pytest.mark.parametrize("name", FAMILIES)
def test_a_reduced_training_learns_something(name: str) -> None:
    """Few steps with the made-up sample: enough to see the loss go down, and to say nothing else."""
    family = registry.family(name)
    network, preset = family.network(), next(iter(family.info.presets))
    budget = replace(network.budget(preset), steps=60, batch_size=16)
    record = fit(family, network.build(preset, seed=0), budget, seed=0, device="cpu")
    curve = [loss for _, loss in record.loss_curve]
    assert np.mean(curve[-5:]) < np.mean(curve[:5])


# Recipes


@pytest.mark.parametrize("name", RECIPES)
def test_a_recipe_goes_with_some_family(name: str) -> None:
    asked = [(registry.family(f).info, variant(PluginKind.RECIPE, name, f)) for f in FAMILIES]
    assert all(spec.recipe.name == name for _, spec in asked)
    assert None in [registry.recipe(name).refuses(info, spec.precision) for info, spec in asked]


@pytest.mark.parametrize("name", RECIPES)
@pytest.mark.parametrize("family", FAMILIES)
def test_a_recipe_tells_what_it_did(workshop: Workshop, name: str, family: str) -> None:
    built = workshop.built(name, family)
    files = {file.path for file in built.files}
    layers = [layer.name for layer in built.layers]
    assert built.format == registry.recipe(name).format
    assert built.identity is ModelIdentity.SAME  # a recipe never trains
    assert "main" in built.graphs
    assert "reference.npz" in files
    assert len(set(layers)) == len(layers) > 0
    if built.declared.weights is DType.FP32:
        assert built.quantized == ()
    else:
        assert built.quantized
        assert set(built.quantized).isdisjoint(built.skipped)
        assert {*built.quantized, *built.skipped} == set(layers)
        with np.load(built.root / "reference.npz", allow_pickle=False) as stored:
            assert any(key.startswith("expected.") for key in stored)


@pytest.mark.parametrize("name", RECIPES)
@pytest.mark.parametrize("family", FAMILIES)
def test_the_same_request_gives_the_same_file(workshop: Workshop, tmp_path: Path, name: str, family: str) -> None:
    built = workshop.built(name, family)
    again = workshop.build(variant(PluginKind.RECIPE, name, family), registry.family(family), tmp_path / "again")
    assert again.sha256 == built.sha256
    assert keep(built, workshop.folders.store).root.name == built.sha256


@pytest.mark.parametrize("name", RECIPES)
@pytest.mark.parametrize("family", FAMILIES)
def test_a_file_that_is_published_says_nothing_about_this_computer(workshop: Workshop, name: str, family: str) -> None:
    built = workshop.built(name, family)
    for file in built.files:
        content = (built.root / file.path).read_bytes()
        for secret in (str(Path.home()), f"/{getpass.getuser()}/", str(built.root)):
            assert secret.encode() not in content, file.path


# Transforms


@pytest.mark.parametrize("name", TRANSFORMS)
def test_a_technique_goes_with_some_family(name: str) -> None:
    technique = registry.transform(name)
    asked = [(registry.family(f).info, variant(PluginKind.TRANSFORM, name, f)) for f in FAMILIES]
    assert all(spec.transforms[-1].name == name for _, spec in asked)
    assert None in [technique.refuses(info, spec.transforms[-1].parameters) for info, spec in asked]
    assert technique.refuses(asked[0][0], {"an option that nobody has": 1})


@pytest.mark.parametrize("name", TRANSFORMS)
@pytest.mark.parametrize("model", FAMILIES)
def test_a_technique_can_be_rebuilt_and_says_its_control(
    workshop: Workshop, tmp_path: Path, name: str, model: str
) -> None:
    family, asked, source = (
        registry.family(model),
        variant(PluginKind.TRANSFORM, name, model),
        workshop.checkpoint(model),
    )
    technique, parameters = registry.transform(name), asked.transforms[-1].parameters
    if reason := technique.refuses(family.info, parameters):
        pytest.skip(f"{name} refuses {model}: {reason}")
    budget = replace(family.network().budget(asked.preset), steps=3, batch_size=4)
    calibration = asked.calibration or CalibrationSpec(size=8)
    request = TransformRequest(family, source, parameters, budget, calibration, 0, "cpu", tmp_path / "made")
    result = technique.apply(request)
    assert result.variant.transforms[-1].name == name
    assert result.variant.identity is technique.identity
    assert source.sha256 in result.variant.provenance.parents

    restored = weights.restore(family, result.variant)
    again = weights.save(restored, model, asked.preset, tmp_path / "again", transforms=result.variant.transforms)
    assert again.files[0].sha256 == result.variant.files[0].sha256

    if result.record is None or result.control is None:
        return
    assert technique.identity is ModelIdentity.DIFFERENT
    if result.control.budget == budget:
        twin = fit(family, weights.restore(family, result.control.start), budget, seed=0, device="cpu")
        assert twin.data_order_sha256 == result.record.data_order_sha256


# Engines


def session_file(engine: str, artifact: Artifact, folder: Path) -> Artifact:
    """What the engine opens: the same file or, if it compiles, what it made of it for this machine."""
    if not registry.card(PluginKind.ENGINE, engine).compiles:
        return artifact
    folder.mkdir()
    return registry.engine(target(engine).engine).prepare(artifact, target(engine).device, folder)


@pytest.mark.parametrize("name", ENGINES)
@pytest.mark.parametrize("recipe", RECIPES)
@pytest.mark.parametrize("model", FAMILIES)
def test_an_engine_answers_what_the_file_says(
    workshop: Workshop, tmp_path: Path, name: str, recipe: str, model: str
) -> None:
    family, artifact, asked = registry.family(model), workshop.built(recipe, model), target(name)
    engine = registry.engine(asked.engine)
    done = 0
    for graph in artifact.graphs:
        if engine.refuses(artifact, asked.device, graph=graph) is None:
            ready = session_file(name, artifact, tmp_path / graph)
            session = engine.load(ready, asked.device, graph=graph)
            for batch in (1, 2, 8):
                found = compare(ready, family.whole(graph, session), batch=batch)
                right = found.sqnr_db if found.expected_db is None else found.expected_db
                assert right > (20 if artifact.quantized else 60), (graph, batch)
            with pytest.raises(TraceDisabled):
                session.report()
            session.close()
            done += 1
    if not done:
        pytest.skip(f"{name} refuses every graph")


@pytest.mark.parametrize("name", ENGINES)
@pytest.mark.parametrize("model", FAMILIES)
def test_an_engine_tells_what_it_ran(workshop: Workshop, tmp_path: Path, name: str, model: str) -> None:
    asked, artifact = target(name), workshop.built("onnx_float", model)
    engine = registry.engine(asked.engine)
    if reason := engine.refuses(artifact, asked.device):
        pytest.skip(f"{name} refuses it: {reason}")
    ready = session_file(name, artifact, tmp_path / "ready")
    session = engine.load(ready, asked.device, trace=True)
    found = compare(ready, session.run, batch=2)
    report = session.report()
    session.close()
    outcome = classify(report, found, minimum_sqnr_db=60)
    assert outcome in (Outcome.NATIVE, Outcome.PARTIAL, Outcome.CONVERTED, Outcome.UNVERIFIED)
    assert report.requested == Precision()
    assert engine.info.name == name
    assert engine.info.versions
    assert engine.info.licenses
    assert engine.info.telemetry in ("none", "disabled")


def test_a_kept_file_opens_in_another_place(workshop: Workshop, tmp_path: Path) -> None:
    built = keep(workshop.built("onnx_float", "synthetic"), tmp_path)
    assert open_artifact(built.root) == built
