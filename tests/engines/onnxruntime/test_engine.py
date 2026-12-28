"""ONNX Runtime: what it says it ran is what its profile says."""

import gc
import tempfile
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from edgeforge import registry
from edgeforge.contracts.arrays import Json
from edgeforge.contracts.artifact import Artifact, Step
from edgeforge.contracts.compression import RecipeRequest
from edgeforge.contracts.engine import Engine, ProviderFallback, TraceDisabled
from edgeforge.contracts.precision import DType, Precision
from edgeforge.contracts.variant import CalibrationSpec, Device, DeviceKind
from edgeforge.engines.onnxruntime import engine as implementation
from edgeforge.recipes.onnx_static.recipe import WRITTEN
from edgeforge.store import weights

FAMILY = registry.family("synthetic")


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Artifact]:
    """The network with attention, in FP32 and in INT8."""
    folder = tmp_path_factory.mktemp("onnxruntime")
    module = FAMILY.network().build("tiny-attention", seed=0)
    checkpoint = weights.save(module, "synthetic", "tiny-attention", folder / "weights")
    asked = RecipeRequest("fp32", FAMILY, checkpoint, Precision(), None, {}, {}, folder / "fp32")
    plain = registry.recipe("onnx_float").build(asked)
    asked = replace(asked, variant="int8", precision=WRITTEN, calibration=CalibrationSpec(size=32), base=plain)
    return {"fp32": plain, "int8": registry.recipe("onnx_static").build(replace(asked, workdir=folder / "int8"))}


def engine(**options: Json) -> Engine:
    return registry.engine(Step("onnxruntime", options))


@pytest.mark.parametrize(
    ("variant", "found"), [("fp32", {"fp32": 10}), ("int8", {"int8": 8, "fp32": 2})], ids=["fp32", "int8"]
)
def test_the_account_comes_from_the_profile(built: dict[str, Artifact], variant: str, found: dict[str, int]) -> None:
    """Eight products have weights. The two of the attention have none, and stay in floating point."""
    session = engine().load(built[variant], Device(), trace=True)
    session.run(FAMILY.inputs(batch=2, length=None, seed=0))
    report = session.report()
    heavy = [operator for operator in report.operators if operator.kind in ("conv", "matmul", "attention")]
    assert Counter(operator.compute for operator in heavy) == found
    assert {operator.provider for operator in heavy} == {"CPUExecutionProvider"}
    assert report.effective_options == {"optimization": "all"}
    session.close()


def test_without_optimizing_the_pairs_are_only_imitated(built: dict[str, Artifact]) -> None:
    session = engine(optimization="none").load(built["int8"], Device(), trace=True)
    session.run(FAMILY.inputs(batch=2, length=None, seed=0))
    assert session.report().share(DType.INT8) == 0
    session.close()


def test_a_session_for_the_clock_has_nothing_to_tell(built: dict[str, Artifact]) -> None:
    session = engine().load(built["fp32"], Device())
    with pytest.raises(TraceDisabled):
        session.report()
    traced = engine().load(built["fp32"], Device(), trace=True)
    with pytest.raises(TraceDisabled):
        traced.sibling().report()
    traced.close()


@pytest.mark.parametrize("read", [True, False])
def test_the_profile_does_not_stay_on_disk(
    built: dict[str, Artifact], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read: bool
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    session = engine().load(built["fp32"], Device(), trace=True)
    session.run(FAMILY.inputs(batch=1, length=None, seed=0))
    assert list(tmp_path.iterdir())
    if read:
        session.report()
    session.close()
    del session
    gc.collect()
    assert list(tmp_path.iterdir()) == []


def test_it_refuses_without_opening_the_file(built: dict[str, Artifact]) -> None:
    lost = replace(built["fp32"], root=Path("nowhere"))
    assert engine().refuses(lost, Device()) is None
    assert "'torch'" in str(engine().refuses(replace(lost, format="torch"), Device()))
    assert "'cuda'" in str(engine().refuses(lost, Device(DeviceKind.CUDA)))


def test_an_option_that_does_not_exist_is_an_error() -> None:
    for options in ({"optimisation": "all"}, {"optimization": "some"}):
        with pytest.raises(ValueError, match="optimi"):
            engine(**options)


def test_working_on_another_device_is_an_error(built: dict[str, Artifact], monkeypatch: pytest.MonkeyPatch) -> None:
    class Elsewhere(implementation.Native):
        def __init__(self, model: Path, **options: object) -> None:
            super().__init__(model)
            self.providers = ("CUDAExecutionProvider", "CPUExecutionProvider")

    monkeypatch.setattr(implementation, "Native", Elsewhere)
    with pytest.raises(ProviderFallback, match="CUDAExecutionProvider"):
        engine().load(built["fp32"], Device())


@pytest.mark.parametrize(("switch", "told"), [("1", "disabled"), ("0", "unknown")])
def test_it_says_whether_telemetry_is_off(monkeypatch: pytest.MonkeyPatch, switch: str, told: str) -> None:
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", switch)
    assert engine().info.telemetry == told
