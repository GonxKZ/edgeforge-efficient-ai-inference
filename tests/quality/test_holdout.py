"""The test split opens once, for one question, and the ledger is written first."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest

from edgeforge import results
from edgeforge.contracts.artifact import Step
from edgeforge.contracts.engine import CellSpec
from edgeforge.contracts.quality import GatePolicy, HoldoutPermit
from edgeforge.contracts.variant import Device, EngineSpec
from edgeforge.quality.holdout import HoldoutRefused, Ledger, check, unlock

type Cell = Callable[..., CellSpec]


def test_the_ledger_is_written_before_the_key(cell: Cell, policy: GatePolicy, tmp_path: Path) -> None:
    permit = unlock(policy, [cell("int8")], [cell("fp32")], tmp_path, limit=50)
    assert permit == HoldoutPermit("vision", tmp_path / "vision.json")
    (written,) = results.load(tmp_path, "vision", Ledger)
    assert (written.candidates, written.references, written.limit) == ((cell("int8"),), (cell("fp32"),), 50)
    check(permit, cell("int8"))
    check(permit, cell("fp32"))


def test_the_same_question_can_be_asked_again(cell: Cell, policy: GatePolicy, tmp_path: Path) -> None:
    """A run that was cut goes on. The order of the candidates does not matter."""
    asked = [cell("int8"), cell("zeros")]
    first = unlock(policy, asked, [cell("fp32")], tmp_path)
    before = first.ledger.read_bytes()
    assert unlock(policy, asked[::-1], [cell("fp32"), cell("fp32")], tmp_path) == first
    assert first.ledger.read_bytes() == before


def test_another_question_is_refused(cell: Cell, policy: GatePolicy, tmp_path: Path) -> None:
    int8, plain = cell("int8"), [cell("fp32")]
    unlock(policy, [int8], plain, tmp_path, limit=50)
    before = (tmp_path / "vision.json").read_bytes()
    elsewhere = replace(int8, target=EngineSpec(Step("openvino")))
    two_threads = replace(int8, target=EngineSpec(Step("onnxruntime"), Device(threads=2)))
    for candidates in ([cell("zeros")], [int8, cell("zeros")], [elsewhere], [two_threads]):
        with pytest.raises(HoldoutRefused, match="for another question"):
            unlock(policy, candidates, plain, tmp_path, limit=50)
    for limit in (None, 51):
        with pytest.raises(HoldoutRefused, match="for another question"):
            unlock(policy, [int8], plain, tmp_path, limit=limit)
    wider = replace(policy, suites=(replace(policy.suites[0], acceptable=0.02),))
    for margins in (wider, replace(policy, minimum_sqnr_db=10.0)):
        with pytest.raises(HoldoutRefused, match="for another question"):
            unlock(margins, [int8], plain, tmp_path, limit=50)
    assert (tmp_path / "vision.json").read_bytes() == before


def test_three_candidates_at_most(cell: Cell, policy: GatePolicy, tmp_path: Path) -> None:
    for candidates in ([], [cell(name) for name in ("a", "b", "c", "d")]):
        with pytest.raises(HoldoutRefused, match="one to 3 candidates"):
            unlock(policy, candidates, [cell("fp32")], tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_a_key_opens_only_what_the_ledger_names(cell: Cell, policy: GatePolicy, tmp_path: Path) -> None:
    permit = unlock(policy, [cell("int8")], [cell("fp32")], tmp_path)
    for wrong in (cell("zeros"), cell("int8", batch=2), cell("int8", artifact="0" * 64), cell("int8", family="series")):
        with pytest.raises(HoldoutRefused):
            check(permit, wrong)
    for made_by_hand in (None, HoldoutPermit("vision", tmp_path / "invented.json")):
        with pytest.raises(HoldoutRefused):
            check(made_by_hand, cell("int8"))
