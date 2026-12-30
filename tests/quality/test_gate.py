"""The gate: what it accepts, and what it does not pretend to judge."""

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

from edgeforge import serde
from edgeforge.contracts.engine import CellSpec
from edgeforge.contracts.quality import GatePolicy, QualityTable, SuitePolicy, Verdict
from edgeforge.quality.gate import Scored, decide, refuses
from edgeforge.quality.noninferiority import NotPaired

type Answers = Callable[..., QualityTable]
type Cell = Callable[..., CellSpec]


def scored(cell: CellSpec, *tables: QualityTable) -> Scored:
    return Scored(cell, {table.suite.name: table for table in tables})


@pytest.mark.parametrize(
    ("wrong", "verdict", "grade", "code"),
    [
        (0, Verdict.ACCEPTED, "equivalent", 0),
        (3, Verdict.ACCEPTED, "acceptable", 0),
        (10, Verdict.INSUFFICIENT, None, 2),
        (60, Verdict.REJECTED, None, 1),
    ],
)
def test_the_answers_decide(
    table: Answers, cell: Cell, policy: GatePolicy, wrong: int, verdict: Verdict, grade: str | None, code: int
) -> None:
    right = np.ones(1000, bool)
    plain, variant = scored(cell("fp32"), table(right)), right.copy()
    variant[:wrong] = False
    found = decide(policy, plain, scored(cell("int8"), table(variant)))
    assert (found.verdict, found.grade, found.exit_code) == (verdict, grade, code)
    assert (found.cell.variant, found.against.variant) == ("int8", "fp32")
    assert found.data_sha256 == {"accuracy": "d" * 64}
    assert found.policy_sha256 == serde.fingerprint(policy)


def test_judging_several_at_once_is_harder(table: Answers, cell: Cell, policy: GatePolicy) -> None:
    """Choosing the best of three with the same data finds a good one by chance more easily."""
    plain, same = scored(cell("fp32"), table([True] * 300)), scored(cell("int8"), table([True] * 300))
    assert decide(policy, plain, same).verdict is Verdict.ACCEPTED
    together = decide(policy, plain, same, judged_together=3)
    assert together.verdict is Verdict.INSUFFICIENT
    assert together.checks[0].alpha == pytest.approx(0.05 / 3)


def test_every_measure_must_pass(table: Answers, cell: Cell, policy: GatePolicy) -> None:
    both = replace(policy, suites=(*policy.suites, SuitePolicy("robust", 0.005, 0.01)))
    first = table([True] * 1000)
    second = table([True] * 1000, replace(first.suite, name="robust"))
    worse, broken = (table([False] * wrong + [True] * (1000 - wrong), second.suite) for wrong in (3, 500))
    plain = scored(cell("fp32"), first, second)
    for answers, verdict, grade in (
        (second, Verdict.ACCEPTED, "equivalent"),
        (worse, Verdict.ACCEPTED, "acceptable"),
        (broken, Verdict.REJECTED, None),
    ):
        found = decide(both, plain, scored(cell("int8"), first, answers))
        assert (found.verdict, found.grade) == (verdict, grade)
    with pytest.raises(NotPaired, match="'robust'"):
        decide(both, scored(cell("fp32"), first), scored(cell("int8"), first, second))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"suites": (SuitePolicy("acuracy", 0.01, 0.02),)}, "there is only: accuracy"),
        ({"suites": (SuitePolicy("accuracy", 0.5, 1.0),)}, "0.01 is one point"),
        ({"suites": (SuitePolicy("accuracy", 0.02, 0.01),)}, "the narrow one first"),
        ({"suites": (SuitePolicy("accuracy", 0.01, 0.02, worst_group=0.05),)}, "worst group"),
        ({"baselines": ("majority-class",)}, "simple methods"),
    ],
)
def test_it_says_what_it_cannot_judge(
    table: Answers, cell: Cell, policy: GatePolicy, change: dict[str, object], message: str
) -> None:
    """Ignoring a limit of the policy would publish models that nobody has judged."""
    answers = table([True] * 1000)
    assert refuses(policy, [answers.suite]) is None
    assert message in str(refuses(replace(policy, **change), [answers.suite]))
    with pytest.raises(ValueError, match=message):
        decide(replace(policy, **change), scored(cell("fp32"), answers), scored(cell("int8"), answers))


def test_a_continuous_measure_waits_for_its_test(table: Answers, policy: GatePolicy) -> None:
    suite = replace(table([True]).suite, kind="continuous")
    assert "continuous" in str(refuses(policy, [suite]))


@pytest.mark.parametrize("change", [{"suites": ()}, {"alpha": 0.0}, {"alpha": 0.5}, {"power": 1.0}])
def test_a_policy_without_sense_is_refused(policy: GatePolicy, change: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"policy names|alpha goes"):
        replace(policy, **change)
    with pytest.raises(ValueError, match="none twice"):
        replace(policy, suites=policy.suites * 2)
