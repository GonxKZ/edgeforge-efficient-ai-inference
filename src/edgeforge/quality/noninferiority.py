"""Tango's test for two paired proportions: does the variant lose less than the margin?"""

from collections.abc import Callable
from math import sqrt

import numpy as np
from scipy.stats import norm

from edgeforge.contracts.quality import CheckResult, Interval, QualityTable, Verdict


class NotPaired(ValueError):
    """The two tables do not describe the same examples."""


def score(gained: int, lost: int, n: int, margin: float) -> float:
    """How far the answers are from a loss of `margin`: positive if they lost less.

    `gained` only the variant gets right and `lost`, only the reference. A negative margin is a gain,
    and it is the same question with the two models swapped.
    """
    if margin < 0:
        return -score(lost, gained, n, -margin)
    a, b, c = 2 * n, -gained - lost - (2 * n - gained + lost) * margin, lost * margin * (margin + 1)
    q = (sqrt(b * b - 4 * a * c) - b) / (2 * a)
    variance = n * (2 * q - margin * (margin + 1))
    return (gained - lost + n * margin) / sqrt(variance) if variance > 0 else 0.0


def _root(function: Callable[[float], float], low: float, high: float) -> float:
    for _ in range(60):
        middle = (low + high) / 2
        low, high = (middle, high) if function(middle) < 0 else (low, middle)
    return (low + high) / 2


def tango(
    reference: QualityTable, variant: QualityTable, *, name: str, margin: float, alpha: float = 0.05, power: float = 0.8
) -> CheckResult:
    same = reference.suite == variant.suite and reference.data_sha256 == variant.data_sha256
    if not same or not np.array_equal(reference.example, variant.example):
        raise NotPaired("both tables must come from the same examples in the same order")
    n = len(reference.value)
    gained, lost = (
        int(((variant.value == 1) & (reference.value == 0)).sum()),
        int(((variant.value == 0) & (reference.value == 1)).sum()),
    )
    z = float(norm.ppf(1 - alpha))
    drop = (lost - gained) / n
    # A loss of `d` is still credible while the test of margin `d` gives a score between -z and z.
    worst = _root(lambda d: score(gained, lost, n, d) - z, drop, 1 - 1e-9)
    best = _root(lambda d: score(gained, lost, n, d) + z, 1e-9 - 1, drop)
    verdict = Verdict.ACCEPTED if worst < margin else Verdict.REJECTED if best > margin else Verdict.INSUFFICIENT
    changed = (
        None
        if reference.answer is None or variant.answer is None
        else float((reference.answer != variant.answer).mean())
    )
    disagree = (gained + lost) / n
    needed = (
        int(np.ceil((z + float(norm.ppf(power))) ** 2 * max(disagree, 1 / n) / margin**2))
        if verdict is Verdict.INSUFFICIENT
        else None
    )
    return CheckResult(
        name, "tango", Interval(drop, best, worst, 1 - 2 * alpha), margin, alpha, n, changed, needed, verdict
    )
