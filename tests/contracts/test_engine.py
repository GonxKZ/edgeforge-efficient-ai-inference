"""What each cell of the compatibility table is called, from what the engine says it ran."""

import math

import pytest

from edgeforge.contracts.engine import CellSpec, ExecutionReport, Fidelity, OperatorRun, Outcome, classify
from edgeforge.contracts.precision import DType, Precision
from edgeforge.contracts.variant import Device, DeviceKind, EngineSpec, Step

INT8 = Precision(weights=DType.INT8, compute=DType.INT8)
RIGHT = Fidelity(sqnr_db=40.0, max_abs=0.1, agreement=1.0)


def ran(*types: str) -> ExecutionReport:
    heavy = tuple(OperatorRun(f"n{i}", "matmul", "MatMul", "CPU", t, None, None) for i, t in enumerate(types))
    light = OperatorRun("relu", "other", "Relu", "CPU", "fp32", None, None)
    return ExecutionReport(INT8, (*heavy, light), ("CPU",), {}, (), {})


@pytest.mark.parametrize(
    ("report", "outcome"),
    [
        (ran("int8", "int8"), Outcome.NATIVE),
        (ran("int8", "fp32"), Outcome.PARTIAL),
        (ran("fp32", "fp32"), Outcome.CONVERTED),
        (ran(), Outcome.UNVERIFIED),
    ],
)
def test_the_type_that_ran_decides(report: ExecutionReport, outcome: Outcome) -> None:
    assert classify(report, RIGHT, minimum_sqnr_db=20) is outcome


def test_what_the_file_keeps_in_floating_point_is_not_held_against_the_engine() -> None:
    report = ran("int8", "int8", "fp32", "fp32")
    assert classify(report, RIGHT, minimum_sqnr_db=20, left_out=2) is Outcome.NATIVE
    assert classify(report, RIGHT, minimum_sqnr_db=20, left_out=1) is Outcome.PARTIAL


@pytest.mark.parametrize("decibels", [19.9, -1.0, math.nan])
def test_a_wrong_answer_is_wrong_whatever_type_computed_it(decibels: float) -> None:
    assert classify(ran("int8"), Fidelity(decibels, 9.0, 0.1), minimum_sqnr_db=20) is Outcome.WRONG


def test_an_engine_is_judged_by_what_the_file_should_answer() -> None:
    """INT4 moves a language model far from its own FP32: the engine is right if it moves the same."""
    assert classify(ran("int8"), Fidelity(11.0, 1.0, 0.9, expected_db=60.0), minimum_sqnr_db=20) is Outcome.NATIVE
    assert classify(ran("int8"), Fidelity(30.0, 1.0, 0.9, expected_db=5.0), minimum_sqnr_db=20) is Outcome.WRONG


def test_two_cells_never_share_a_key() -> None:
    plain, tuned = Step("onnxruntime"), Step("onnxruntime", {"optimization": "none"})
    targets = [
        EngineSpec(engine, Device(kind, threads, index), name)
        for engine in (plain, tuned)
        for kind, index in ((DeviceKind.CPU, 0), (DeviceKind.CUDA, 0), (DeviceKind.CUDA, 1))
        for threads in (1, 4, 11)
        for name in ("", "again")
    ]
    cells = [
        CellSpec("int8", "synthetic", "", target, graph, batch, length, seed)
        for target in targets
        for graph in ("main", "decode")
        for batch, length in ((1, None), (8, None), (8, 16))
        for seed in (0, 1)
    ]
    assert len({cell.key for cell in cells}) == len(cells)
