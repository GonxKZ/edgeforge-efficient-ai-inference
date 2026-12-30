"""The table and the exit code, from records written by hand."""

from dataclasses import replace
from pathlib import Path

import pytest

from edgeforge import provenance, results
from edgeforge.contracts.artifact import Step
from edgeforge.contracts.engine import EXACT, CellRecord, CellSpec, EngineInfo, Fidelity, Outcome
from edgeforge.contracts.experiment import ExperimentSpec
from edgeforge.contracts.precision import Precision
from edgeforge.contracts.quality import CheckResult, GateDecision, Interval, Split, Verdict
from edgeforge.contracts.variant import Device, DeviceKind, EngineSpec, VariantSpec
from edgeforge.experiment.report import exit_code, markdown

ENGINE = EngineSpec(Step("onnxruntime"))
INFO = EngineInfo("onnxruntime", {}, {}, ("onnx",), (), {}, "none")


def cell(variant: str, target: EngineSpec = ENGINE) -> CellSpec:
    return CellSpec(variant, "synthetic", "", target)


def row(
    variant: str,
    outcome: Outcome = Outcome.NATIVE,
    target: EngineSpec = ENGINE,
    *,
    error: str | None = None,
    sqnr_db: float | None = 30,
) -> CellRecord:
    fidelity, stamp = None if sqnr_db is None else Fidelity(sqnr_db, 0.1, 1.0), provenance.stamp(started=0.0)
    ran = {"Conv[fp32]": 2}
    return CellRecord(cell(variant, target), Precision(), outcome, {}, {}, ran, 0, fidelity, error, INFO, stamp)


def judged(variant: str, verdict: Verdict, against: str = "fp32", target: EngineSpec = ENGINE) -> GateDecision:
    check = CheckResult("stripes", "tango", Interval(0.0, -0.01, 0.01, 0.9), 0.05, 0.05, 1000, 0.0, None, verdict)
    split = Split.VALIDATION
    return GateDecision(cell(variant, target), cell(against, target), "", {}, split, None, (check,), 1, "")


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    variants = tuple(VariantSpec(name, "synthetic", "tiny") for name in ("fp32", "one", "two"))
    results.save(tmp_path, "experiment", [ExperimentSpec("made-up", "?", "fp32", variants, (ENGINE,))])
    results.save(tmp_path, "cells", [row("fp32", sqnr_db=EXACT), row("one"), row("two")])
    results.save(tmp_path, "decisions", [])
    return tmp_path


@pytest.mark.parametrize(
    ("one", "two", "code"),
    [
        (Verdict.ACCEPTED, Verdict.ACCEPTED, 0),
        (Verdict.ACCEPTED, Verdict.INSUFFICIENT, 2),
        (Verdict.ACCEPTED, None, 2),  # it did not run, so there is no decision
        (Verdict.REJECTED, None, 1),
        (Verdict.INSUFFICIENT, Verdict.REJECTED, 1),
    ],
)
def test_the_exit_code_is_that_of_the_worst_variant(folder: Path, one: Verdict, two: Verdict | None, code: int) -> None:
    found = [judged("one", one)] + ([] if two is None else [judged("two", two)])
    results.save(folder, "decisions", [*found, judged("one", Verdict.REJECTED, against="one.control")])
    assert exit_code(folder) == code


def test_a_message_never_breaks_the_table(folder: Path) -> None:
    long = "cannot open a|b\nsecond line " + "x" * 400
    refused = row("one", Outcome.REJECTED, error=long, sqnr_db=None)
    results.save(folder, "cells", [row("fp32", sqnr_db=EXACT), refused, row("two")])
    lines = [line for line in markdown(folder).splitlines() if line.startswith("| ")]
    assert len(lines) == 5
    assert "| exact |" in lines[2]
    assert "rejected: cannot open a\\|b second line xxx" in lines[3]
    assert lines[3].count("x") < 300
    assert "| 30.0 |" in lines[4]


@pytest.mark.parametrize(
    ("found", "told"),
    [
        (row("one"), "native: 2 Conv[fp32]"),
        (row("one", Outcome.WRONG, sqnr_db=12), "wrong: 12.0 dB from what the file should answer, with 2 Conv[fp32]"),
        (row("one", Outcome.WRONG, error="NotFinite: logits"), "wrong: NotFinite: logits, with 2 Conv[fp32]"),
        (row("one", Outcome.CRASHED, error="exit code -9"), "crashed: exit code -9, with 2 Conv[fp32]"),
    ],
    ids=["native", "wrong", "wrong after the trace", "dead after the trace"],
)
def test_a_row_says_why_and_with_what(folder: Path, found: CellRecord, told: str) -> None:
    results.save(folder, "cells", [found])
    assert f"| {told} | {found.fidelity.sqnr_db if found.fidelity else 0:.1f} |" in markdown(folder)


def test_a_rejection_on_one_card_is_not_hidden_by_another_card(folder: Path) -> None:
    first, second = (EngineSpec(Step("tensorrt"), Device(DeviceKind.CUDA, index=i), f"card-{i}") for i in (0, 1))
    results.save(folder, "cells", [row("one", target=first), row("one", target=second)])
    found = [judged("one", Verdict.REJECTED, target=first), judged("one", Verdict.ACCEPTED, target=second)]
    results.save(folder, "decisions", found)
    assert exit_code(folder) == 1
    shown = [line.split(" | ") for line in markdown(folder).splitlines() if line.startswith("| one ")]
    assert [(cells[2], cells[-1]) for cells in shown] == [
        ("card-0: tensorrt (cuda:0, 1 thread)", "rejected |"),
        ("card-1: tensorrt (cuda:1, 1 thread)", "accepted |"),
    ]


@pytest.mark.parametrize(("limit", "said"), [(None, False), (5000, False), (1000, True)])
def test_the_report_says_that_there_were_fewer_examples_only_if_there_were(
    folder: Path, limit: int | None, said: bool
) -> None:
    """A thousand were judged: with a limit of five thousand, those are all that there are."""
    (spec,) = results.load(folder, "experiment", ExperimentSpec)
    results.save(folder, "experiment", [replace(spec, limit=limit)])
    results.save(folder, "decisions", [judged("one", Verdict.ACCEPTED)])
    assert ("Limited by the experiment to 1000 examples of `stripes`." in markdown(folder)) is said
    assert ("Limited" in markdown(folder)) is said
