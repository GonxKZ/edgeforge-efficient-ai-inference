"""Tango's test: against its own definition, and against models whose loss is known."""

from collections.abc import Callable
from dataclasses import replace
from math import log, sqrt

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from scipy.stats import norm

from edgeforge.contracts.quality import QualityTable, Verdict
from edgeforge.quality.noninferiority import NotPaired, score, tango

type Answers = Callable[..., QualityTable]


def by_likelihood(gained: int, lost: int, n: int, margin: float) -> float:
    """The same score, searching for the most likely probabilities instead of solving the equation."""

    def likely(p: float) -> float:
        return gained * log(p) + lost * log(p + margin) + (n - gained - lost) * log(1 - 2 * p - margin)

    low, high = max(0.0, -margin) + 1e-12, (1 - margin) / 2 - 1e-12
    for _ in range(100):  # it has a single peak: each turn leaves out the third that cannot hold it
        left, right = low + (high - low) / 3, high - (high - low) / 3
        low, high = (left, high) if likely(left) < likely(right) else (low, right)
    return (gained - lost + n * margin) / sqrt(n * (2 * low + margin - margin**2))


def test_it_is_the_score_of_the_most_likely_model() -> None:
    draw = np.random.default_rng(0)
    for _ in range(300):
        n = int(draw.integers(50, 3000))
        gained, lost = (int(draw.integers(1, n // 4)) for _ in range(2))
        margin = float(draw.uniform(-0.5, 0.5))
        assert score(gained, lost, n, margin) == pytest.approx(by_likelihood(gained, lost, n, margin), abs=1e-5)


@given(st.integers(0, 200), st.integers(0, 200), st.integers(1, 600), st.floats(0.001, 0.9))
def test_swapping_the_models_changes_the_sign(gained: int, lost: int, same: int, margin: float) -> None:
    n = gained + lost + same
    assert score(gained, lost, n, margin) == -score(lost, gained, n, -margin)


@given(st.integers(0, 200), st.integers(0, 200), st.integers(1, 600))
def test_without_a_margin_it_is_the_test_of_mcnemar(gained: int, lost: int, same: int) -> None:
    expected = (gained - lost) / sqrt(gained + lost) if gained + lost else 0
    assert score(gained, lost, gained + lost + same, 0.0) == pytest.approx(expected)


@pytest.mark.parametrize(("gains", "loses"), [(0.03, 0.05), (0.01, 0.02), (0.0005, 0.0105)])
def test_a_model_right_at_the_margin_is_accepted_one_time_in_twenty(gains: float, loses: float) -> None:
    drawn = np.random.default_rng(0).multinomial(1000, [gains, loses, 1 - gains - loses], 4000)
    accepted = [score(int(g), int(b), 1000, loses - gains) > norm.ppf(0.95) for g, b, _ in drawn]
    assert 0.03 < np.mean(accepted) < 0.065


def answers(table: Answers, gained: int, lost: int, n: int) -> tuple[QualityTable, QualityTable]:
    """Two models that only differ in the first examples: `gained` for the variant, and then `lost`."""
    reference, variant = np.ones(n, bool), np.ones(n, bool)
    reference[:gained], variant[gained : gained + lost] = False, False
    return table(reference), table(variant)


@pytest.mark.parametrize(
    ("gained", "lost", "n", "verdict"),
    [
        (0, 0, 1000, Verdict.ACCEPTED),
        (5, 5, 1000, Verdict.ACCEPTED),
        (0, 699, 1000, Verdict.REJECTED),  # it loses seventy points: that is not a lack of proof
        (30, 0, 1000, Verdict.ACCEPTED),
        (0, 0, 20, Verdict.INSUFFICIENT),
        (0, 10, 1000, Verdict.INSUFFICIENT),
        (0, 12, 1000, Verdict.INSUFFICIENT),  # it lost more than the margin, and that could still be bad luck
    ],
)
def test_the_three_verdicts(table: Answers, gained: int, lost: int, n: int, verdict: Verdict) -> None:
    found = tango(*answers(table, gained, lost, n), name="accuracy", margin=0.01)
    assert found.verdict is verdict
    assert found.loss.value == (lost - gained) / n
    assert found.loss.lower <= found.loss.value <= found.loss.upper
    assert found.changed == (lost + gained) / n
    assert (found.needed is not None) == (verdict is Verdict.INSUFFICIENT)


def test_more_power_asks_for_more_examples(table: Answers) -> None:
    pair = answers(table, 10, 10, 200)
    some, more = (tango(*pair, name="accuracy", margin=0.01, power=power).needed for power in (0.8, 0.95))
    assert some is not None
    assert more is not None
    assert 200 < some < more


@pytest.mark.parametrize(
    "change", [{"data_sha256": "e" * 64}, {"example": np.arange(100)[::-1]}, {"suite": None}], ids=str
)
def test_answers_to_other_questions_are_not_compared(table: Answers, change: dict[str, object]) -> None:
    reference, variant = answers(table, 1, 1, 100)
    changed = {k: replace(variant.suite, name="another") if v is None else v for k, v in change.items()}
    with pytest.raises(NotPaired):
        tango(reference, replace(variant, **changed), name="accuracy", margin=0.01)
