"""The draw that sets the scales."""

import numpy as np
import pytest

from edgeforge.contracts.variant import CalibrationSpec
from edgeforge.quantize.calibration import stratified

GROUPS = np.repeat([0, 1, 2], [10, 50, 200])


def test_every_group_gives_the_same_or_one_more() -> None:
    chosen = stratified(CalibrationSpec(size=20), GROUPS)
    assert len(set(chosen.tolist())) == 20
    assert sorted(np.bincount(GROUPS[chosen]).tolist()) == [6, 7, 7]


def test_a_small_group_gives_all_it_has() -> None:
    assert np.bincount(GROUPS[stratified(CalibrationSpec(size=60), GROUPS)]).tolist() == [10, 25, 25]


def test_the_draw_can_be_repeated_and_changed() -> None:
    first, again, other = (stratified(CalibrationSpec(size=20, draw=draw), GROUPS) for draw in (0, 0, 1))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


@pytest.mark.parametrize(
    "spec", [CalibrationSpec(size=0), CalibrationSpec(size=261), CalibrationSpec(strategy="first")]
)
def test_what_cannot_be_drawn_is_refused(spec: CalibrationSpec) -> None:
    with pytest.raises(ValueError, match="draw"):
        stratified(spec, GROUPS)
