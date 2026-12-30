"""A whole experiment: what it writes down, what it refuses and what does not stop it."""

import shutil
import time
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import numpy_helper

from edgeforge import registry, results
from edgeforge.contracts.artifact import Artifact, Step
from edgeforge.contracts.compression import RecipeRequest
from edgeforge.contracts.engine import CellRecord, Outcome
from edgeforge.contracts.experiment import ExperimentSpec
from edgeforge.contracts.plugin import PluginKind, PluginSpec
from edgeforge.contracts.precision import DType, Precision
from edgeforge.contracts.quality import GateDecision, GatePolicy, HoldoutPermit, Split, SuitePolicy, Verdict
from edgeforge.contracts.training import TrainingRecord
from edgeforge.contracts.variant import Device, DeviceKind, EngineSpec, VariantSpec
from edgeforge.experiment import build, runner
from edgeforge.experiment.build import WrongExperiment
from edgeforge.experiment.report import exit_code
from edgeforge.experiment.runner import run_experiment
from edgeforge.quality import holdout, tables
from edgeforge.quality.holdout import HoldoutRefused
from edgeforge.recipes.onnx_static.recipe import OnnxStatic
from edgeforge.registry import PluginError
from edgeforge.serde import Unreadable
from edgeforge.settings import Folders
from edgeforge.store.files import keep, open_artifact, record

ORT, SIMULATED = EngineSpec(Step("onnxruntime")), EngineSpec(Step("simulated"))
TWO_THREADS = EngineSpec(Step("onnxruntime"), Device(threads=2), "two-threads")
Rows = Mapping[tuple[str, str], CellRecord]


def cells(folder: Path) -> Rows:
    return {(r.cell.variant, r.cell.target.label): r for r in results.load(folder, "cells", CellRecord)}


def decisions(folder: Path) -> tuple[GateDecision, ...]:
    return results.load(folder, "decisions", GateDecision)


def pruned(plain: VariantSpec, zeros: float, **budget: int) -> VariantSpec:
    parameters = {"zeros": zeros, "budget": {"steps": 6, **budget}}
    return replace(plain, name=f"zeros-{zeros * 100:.0f}", transforms=(Step("magnitude", parameters),))


def test_a_compressed_file_is_compared_with_the_original(
    shared: Folders, spec: ExperimentSpec, policy: GatePolicy
) -> None:
    folder = run_experiment(spec, policy, shared)
    found = cells(folder)
    assert {name: row.outcome for (name, _), row in found.items()} == {"fp32": Outcome.NATIVE, "int8": Outcome.NATIVE}
    assert found["int8", "onnxruntime-cpu"].kernels == {"QGemm[int8]": 1, "QLinearConv[int8]": 2}
    assert found["int8", "onnxruntime-cpu"].compute_share == {"int8": 1.0}
    (decision,) = decisions(folder)
    assert (decision.cell.variant, decision.against.variant) == ("int8", "fp32")
    assert decision.checks[0].n == 1000
    assert decision.checks[0].loss.lower <= decision.checks[0].loss.value <= decision.checks[0].loss.upper < 0.05
    assert exit_code(folder) == 0
    assert results.load(folder / "training", "tiny-s0", TrainingRecord)[0].parameters == 1364
    assert not list(shared.store.glob("work-*"))


def damaged(original: Artifact, folder: Path) -> Artifact:
    """The same INT8 file with the scales of its weights multiplied by four, as a recipe with a mistake would write it.

    Not those of the activations too: a network with ReLU answers nearly the same if both grow alike.
    """
    shutil.copytree(original.root, folder)
    model = onnx.load(folder / "main.onnx")
    for tensor in model.graph.initializer:
        if tensor.name.endswith("weight__scale"):
            tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor) * np.float32(4), tensor.name))
    onnx.save(model, folder / "main.onnx")
    files = tuple(record(folder, file.path) for file in original.files)
    return replace(original, root=folder, files=files)


def test_the_gate_accepts_a_copy_rejects_a_damaged_file_and_says_when_it_cannot_tell(
    shared: Folders, spec: ExperimentSpec, policy: GatePolicy, tmp_path: Path
) -> None:
    """The margin is the one that the images of `vision` will have: one point."""
    strict = replace(policy, minimum_sqnr_db=-100.0, suites=(SuitePolicy("stripes", 0.005, 0.01),))
    plain, int8 = spec.variants
    first = cells(run_experiment(spec, policy, shared))
    original = open_artifact(shared.store / first["int8", "onnxruntime-cpu"].cell.artifact)
    copy = replace(plain, name="copy", artifact=first["fp32", "onnxruntime-cpu"].cell.artifact)
    broken = replace(int8, name="broken", artifact=keep(damaged(original, tmp_path / "broken"), shared.store).sha256)

    folder = run_experiment(replace(spec, name="copy", variants=(plain, copy)), strict, shared)
    assert decisions(folder)[0].checks[0].loss.value == 0
    assert exit_code(folder) == 0

    folder = run_experiment(replace(spec, name="broken", variants=(plain, broken)), strict, shared)
    assert decisions(folder)[0].checks[0].loss.lower > 0.01
    assert exit_code(folder) == 1

    folder = run_experiment(replace(spec, name="few", variants=(plain, copy), limit=20), strict, shared)
    assert decisions(folder)[0].verdict is Verdict.INSUFFICIENT
    assert (decisions(folder)[0].checks[0].needed or 0) > 20
    assert exit_code(folder) == 2


@pytest.mark.usefixtures("fake_engines")
def test_a_broken_recipe_and_an_engine_that_dies_do_not_stop_the_others(
    shared: Folders, spec: ExperimentSpec, policy: GatePolicy, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = OnnxStatic.build

    def fragile(self: OnnxStatic, request: RecipeRequest) -> Artifact:
        if request.variant == "broken":
            raise RuntimeError(f"cannot write {request.workdir}/main.onnx")
        return real(self, request)

    monkeypatch.setattr(OnnxStatic, "build", fragile)
    plain, int8 = spec.variants
    broken = replace(int8, name="broken", exceptions={"head": Precision()})
    refused = replace(int8, name="refused", precision=Precision(DType.BF16, DType.BF16))
    dies = EngineSpec(Step("faulty", {"fault": "dies", "after": 5}))
    overflows = EngineSpec(Step("faulty", {"fault": "overflows"}), name="overflows")
    later = EngineSpec(Step("faulty", {"fault": "overflows", "after": 5}), name="later")
    asked = replace(spec, name="faults", variants=(plain, broken, refused, int8), engines=(dies, overflows, later, ORT))
    folder = run_experiment(asked, policy, shared)
    found = cells(folder)
    assert found["broken", "onnxruntime-cpu"].outcome is Outcome.REJECTED
    assert found["broken", "onnxruntime-cpu"].error == "RuntimeError: cannot write main.onnx"
    assert found["refused", "onnxruntime-cpu"].outcome is Outcome.REJECTED
    assert "onnx_static: this recipe only writes static INT8" in (found["refused", "onnxruntime-cpu"].error or "")
    assert found["int8", "faulty-cpu"].outcome is Outcome.CRASHED
    assert "exit code -9 during 'evaluate'" in (found["int8", "faulty-cpu"].error or "")
    assert found["int8", "overflows"].outcome is Outcome.WRONG
    assert found["int8", "later"].outcome is Outcome.WRONG  # the sixteen examples of the file came out well
    assert "finite numbers: logits" in (found["int8", "later"].error or "")
    assert found["int8", "onnxruntime-cpu"].outcome is Outcome.NATIVE
    for label in ("faulty-cpu", "later"):  # what the trace said is not lost with what came after
        assert found["int8", label].kernels == found["int8", "onnxruntime-cpu"].kernels
        assert found["int8", label].fidelity == found["int8", "onnxruntime-cpu"].fidelity
    assert [(d.cell.variant, d.cell.target.label) for d in decisions(folder)] == [("int8", "onnxruntime-cpu")]
    assert exit_code(folder) == 2


def test_two_techniques_with_the_same_start_and_the_same_steps_share_their_control(
    shared: Folders, spec: ExperimentSpec, policy: GatePolicy
) -> None:
    plain, _ = spec.variants
    longer = replace(pruned(plain, 0.5, steps=7), name="longer")
    variants = (plain, pruned(plain, 0.8), pruned(plain, 0.9), longer)
    folder = run_experiment(replace(spec, name="control", variants=variants, engines=()), policy, shared)
    found = {name: row for (name, _), row in cells(folder).items()}
    shown = {"fp32", "zeros-80", "zeros-80.control", "zeros-90", "zeros-90.control", "longer", "longer.control"}
    assert set(found) == shown
    assert found["zeros-80.control"].cell.artifact == found["zeros-90.control"].cell.artifact
    assert found["zeros-80.control"].cell.artifact != found["longer.control"].cell.artifact
    pairs = {(d.cell.variant, d.against.variant) for d in decisions(folder)}
    assert {("zeros-80", "fp32"), ("zeros-80", "zeros-80.control"), ("zeros-80.control", "fp32")} <= pairs

    training = folder / "training"
    records = {p.stem: results.load(training, p.stem, TrainingRecord)[0] for p in training.glob("*.json")}
    assert records["zeros-80-s0-1-magnitude"].budget.steps == 6
    assert sorted(r.budget.steps for name, r in records.items() if name.startswith("control-")) == [6, 7]


def test_the_control_of_a_quantized_variant_goes_with_the_same_recipe_and_in_fp32(
    shared: Folders, spec: ExperimentSpec, policy: GatePolicy
) -> None:
    plain, int8 = spec.variants
    both = replace(int8, name="both", transforms=pruned(plain, 0.8).transforms)
    folder = run_experiment(replace(spec, name="stacked", variants=(plain, both), engines=()), policy, shared)
    found = {name: row.requested.weights for (name, _), row in cells(folder).items()}
    assert found == {
        "fp32": DType.FP32,
        "both": DType.INT8,
        "both.control": DType.INT8,
        "both.control-fp32": DType.FP32,
    }
    assert {d.against.variant for d in decisions(folder) if d.cell.variant == "both"} == {"fp32", "both.control"}


def test_each_variant_runs_only_in_its_engines(shared: Folders, spec: ExperimentSpec, policy: GatePolicy) -> None:
    plain, int8 = spec.variants
    mine = replace(int8, engines=("onnxruntime-cpu", "simulated-cpu"))
    engines = (SIMULATED, ORT, TWO_THREADS)
    asked = replace(spec, name="labels", variants=(plain, mine), engines=engines, reference_engine="simulated-cpu")
    folder = run_experiment(asked, policy, shared)
    found = cells(folder)
    assert set(found) == {
        ("fp32", "simulated-cpu"),
        ("int8", "simulated-cpu"),
        ("fp32", "onnxruntime-cpu"),
        ("int8", "onnxruntime-cpu"),
        ("fp32", "two-threads"),
    }
    assert {d.against.target.label for d in decisions(folder)} == {"simulated-cpu"}
    assert len(decisions(folder)) == 4
    imitated = found["int8", "simulated-cpu"]
    assert imitated.outcome is Outcome.SIMULATED
    assert imitated.fidelity is not None
    assert (imitated.fidelity.expected_db or 0) > 100  # PyTorch imitates the file, not only its checkpoint
    assert exit_code(folder) == 0


def test_an_engine_that_is_not_installed_is_left_as_untested(
    shared: Folders, spec: ExperimentSpec, policy: GatePolicy, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = registry.missing

    def lacks(card: PluginSpec) -> tuple[str, ...]:
        return ("a_missing_library",) if card.kind is PluginKind.ENGINE else real(card)

    monkeypatch.setattr(registry, "missing", lacks)
    folder = run_experiment(spec, policy, shared)
    assert {row.outcome for row in cells(folder).values()} == {Outcome.UNTESTED}
    assert "a_missing_library" in (cells(folder)["int8", "onnxruntime-cpu"].error or "")
    assert exit_code(folder) == 2


def test_the_test_split_is_opened_for_one_question(shared: Folders, spec: ExperimentSpec, policy: GatePolicy) -> None:
    final = replace(spec, name="final", split=Split.TEST, limit=40)
    folder = run_experiment(final, policy, shared)
    ledger = shared.results / "holdout/synthetic.json"
    before = ledger.read_text(encoding="utf-8")
    assert decisions(folder)[0].split is Split.TEST
    assert decisions(folder)[0].judged_together == 1

    run_experiment(final, policy, shared)
    assert ledger.read_text(encoding="utf-8") == before

    plain, int8 = spec.variants
    assert int8.calibration is not None
    other = replace(int8, calibration=replace(int8.calibration, size=64))
    for wrong, rules in (
        (replace(final, variants=(plain, other)), policy),
        (replace(final, engines=(TWO_THREADS,)), policy),
        (replace(final, limit=41), policy),
        (final, replace(policy, minimum_sqnr_db=10.0)),
    ):
        with pytest.raises(HoldoutRefused, match="for another question"):
            run_experiment(wrong, rules, shared)
    assert ledger.read_text(encoding="utf-8") == before
    with pytest.raises(HoldoutRefused):
        holdout.check(HoldoutPermit("synthetic", shared.results / "invented.json"), decisions(folder)[0].cell)


def test_candidates_judged_together_divide_alpha(shared: Folders, spec: ExperimentSpec, policy: GatePolicy) -> None:
    final = replace(spec, name="final", split=Split.TEST, limit=40, engines=(ORT, TWO_THREADS))
    found = decisions(run_experiment(final, policy, shared))
    assert [(d.judged_together, d.checks[0].alpha) for d in found] == [(2, policy.alpha / 2)] * 2


@pytest.mark.parametrize(("trains", "seeds", "candidates"), [(True, (0,), 1), (False, (0, 1), 2)])
def test_the_candidates_are_those_of_the_ledger(
    shared: Folders, spec: ExperimentSpec, policy: GatePolicy, trains: bool, seeds: tuple[int, ...], candidates: int
) -> None:
    """Nobody can choose a control, so it does not divide alpha. The file of each seed is another candidate."""
    plain, int8 = spec.variants
    variants = (plain, pruned(plain, 0.8) if trains else int8)
    final = replace(spec, name="final", split=Split.TEST, limit=40, variants=variants, seeds=seeds, engines=())
    found = decisions(run_experiment(final, policy, shared))
    (ledger,) = results.load(shared.results / "holdout", "synthetic", holdout.Ledger)
    assert len(ledger.candidates) == candidates
    assert {d.judged_together for d in found} == {candidates}


def test_the_time_of_a_cell_covers_its_answers(
    shared: Folders, spec: ExperimentSpec, policy: GatePolicy, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The clock jumps a thousand seconds with the answers of each cell, which are the last thing that it does."""
    clock, jumps = time.time, list[str]()

    def late[**P, T](real: Callable[P, T]) -> Callable[P, T]:
        def call(*arguments: P.args, **options: P.kwargs) -> T:
            jumps.append(real.__name__)
            return real(*arguments, **options)

        return call

    monkeypatch.setattr(time, "time", lambda: clock() + 1000 * len(jumps))
    monkeypatch.setattr(runner, "load", late(tables.load))  # an engine
    monkeypatch.setattr(runner, "save", late(tables.save))  # PyTorch, in this same process
    folder = run_experiment(replace(spec, name="time", limit=40, engines=(ORT, SIMULATED)), policy, shared)
    assert jumps == ["load", "load", "save", "save"]
    assert [row.provenance.duration_s // 1000 for row in cells(folder).values()] == [1] * 4


def test_every_seed_has_its_own_rows(shared: Folders, spec: ExperimentSpec, policy: GatePolicy) -> None:
    folder = run_experiment(replace(spec, name="seeds", seeds=(0, 1), limit=40, engines=()), policy, shared)
    rows = results.load(folder, "cells", CellRecord)
    assert [(row.cell.variant, row.cell.seed) for row in rows] == [("fp32", 0), ("int8", 0), ("fp32", 1), ("int8", 1)]
    assert len({row.cell.artifact for row in rows}) == 4
    assert [(d.cell.seed, d.against.seed) for d in decisions(folder)] == [(0, 0), (1, 1)]


def test_what_cannot_be_answered_is_refused_before_training(
    folders: Folders, spec: ExperimentSpec, policy: GatePolicy, monkeypatch: pytest.MonkeyPatch
) -> None:
    def never(*_: object) -> None:
        raise AssertionError("it started to build")

    monkeypatch.setattr(build, "made", never)
    plain, int8 = spec.variants
    wrong: tuple[tuple[ExperimentSpec, GatePolicy, str], ...] = (
        (spec, replace(policy, family="synthetic_text"), "the policy is for 'synthetic_text'"),
        (spec, replace(policy, suites=(SuitePolicy("dots", 0.01, 0.02),)), "'dots'"),
        (replace(spec, suites=("stripes",)), policy, "leave 'suites' and 'scenarios' out"),
        (replace(spec, split=Split.TRAIN), policy, "the networks learned from the 'train' split"),
        (replace(spec, variants=(plain, replace(int8, preset="huge"))), policy, "'huge' is not a network"),
        (replace(spec, engines=(ORT, ORT)), policy, "must be unique and known: onnxruntime-cpu"),
        (replace(spec, reference_engine="nobody"), policy, "must be unique and known: onnxruntime-cpu"),
        (replace(spec, variants=(plain, replace(int8, engines=("nobody",)))), policy, "must be unique and known"),
    )
    for asked, rules, reason in wrong:
        with pytest.raises(WrongExperiment, match=reason):
            run_experiment(asked, rules, folders)
    typos: tuple[ExperimentSpec, ...] = (
        replace(spec, variants=(plain, replace(int8, recipe=Step("onnx_statik")))),
        replace(spec, variants=(plain, replace(int8, transforms=(Step("magnitud"),)))),
        replace(spec, engines=(EngineSpec(Step("onnxruntim")),)),
    )
    for asked in typos:
        with pytest.raises(PluginError, match="is not one of the"):
            run_experiment(asked, policy, folders)
    with pytest.raises(Unreadable, match="optimisation"):
        run_experiment(
            replace(spec, engines=(EngineSpec(Step("onnxruntime", {"optimisation": "all"})),)), policy, folders
        )
    assert not folders.results.exists()


def test_results_that_cannot_be_written_are_known_before_training(
    folders: Folders, spec: ExperimentSpec, policy: GatePolicy, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[str] = []

    def made(_: object, variant: VariantSpec, seed: int) -> None:
        built.append(f"{variant.name}, seed {seed}")

    monkeypatch.setattr(build, "made", made)
    folders.results.write_text("a file with the name of the folder: nobody can write inside, not even root")
    with pytest.raises(OSError, match=folders.results.name):
        run_experiment(spec, policy, folders)
    assert not built


def test_training_on_a_card_that_is_not_there_is_refused(
    folders: Folders, spec: ExperimentSpec, policy: GatePolicy, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(WrongExperiment, match="no NVIDIA card"):
        run_experiment(spec, policy, folders, device=DeviceKind.CUDA)
