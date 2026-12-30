"""Which training examples set the scales. The draw is part of the variant, so that it can be repeated."""

import numpy as np
from numpy.typing import NDArray

from edgeforge.contracts.variant import CalibrationSpec


def stratified(spec: CalibrationSpec, groups: NDArray[np.integer]) -> NDArray[np.int64]:
    """Choose positions without repeating any, with the same number of each group or one more."""
    if spec.strategy != "stratified":
        raise ValueError(f"this family only draws 'stratified' examples, not '{spec.strategy}'")
    if not 0 < spec.size <= len(groups):
        raise ValueError(f"{spec.size} examples cannot be drawn from {len(groups)}")
    order = np.random.default_rng([11, spec.draw]).permutation(len(groups))
    turn = np.empty(len(groups), np.int64)  # first, second, third... of its group
    for group in np.unique(groups):
        mine = order[groups[order] == group]
        turn[mine] = np.arange(len(mine))
    return np.sort(order[np.argsort(turn[order], kind="stable")][: spec.size])
