"""The table and the exit code, from records written by hand."""

from pathlib import Path

import pytest

from edgeforge import provenance, results
from edgeforge.contracts.artifact import Step
from edgeforge.contracts.engine import EXACT, CellRecord, CellSpec, EngineInfo, Fidelity, Outcome
from edgeforge.contracts.experiment import ExperimentSpec
from edgeforge.contracts.precision import Precision
from edgeforge.contracts.quality import CheckResult, GateDecision, Interval, Split, Verdict
from edgeforge.contracts.variant import EngineSpec, VariantSpec
from edgeforge.experiment.report import exit_code, markdown

ENGINE = EngineSpec(Step("onnxruntime"))
INFO = EngineInfo("onnxruntime", {}, {}, ("onnx",), (), {}, "none")


def cell(variant: str) -> CellSpec:
    return CellSpec(variant, "synthetic", "", ENGINE)


def row(
    variant: str, outcome: Outcome = Outcome.NATIVE, *, error: str | None = None, sqnr_db: float = 30
) -> CellRecord:
    fidelity = None if error else Fidelity(sqnr_db, 0.1, 1.0)
    stamp = provenance.stamp(started=0.0)
    return CellRecord(cell(variant), Precision(), outcome, {}, {}, {"Conv[fp32]": 2}, 0, fidelity, error, INFO, stamp)


def judged(variant: str, verdict: Verdict, against: str = "fp32") -> GateDecision:
    check = CheckResult("stripes", "tango", Interval(0.0, -0.01, 0.01, 0.9), 0.05, 0.05, 1000, 0.0, None, verdict)
    return GateDecision(cell(variant), cell(against), "", {}, Split.VALIDATION, None, (check,), 1, "")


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
    results.save(folder, "cells", [row("fp32", sqnr_db=EXACT), row("one", Outcome.REJECTED, error=long), row("two")])
    lines = [line for line in markdown(folder).splitlines() if line.startswith("| ")]
    assert len(lines) == 5
    assert "| exact |" in lines[2]
    assert "rejected: cannot open a\\|b second line xxx" in lines[3]
    assert lines[3].count("x") < 300
    assert "| 30.0 |" in lines[4]
