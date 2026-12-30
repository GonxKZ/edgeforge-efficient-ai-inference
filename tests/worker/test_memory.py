"""The memory of a cell: its peak must not have what was loaded before."""

import numpy as np

from edgeforge.worker import memory

LARGE = 64 << 20  # bytes: a block of this size goes back to the system as soon as it is released


def test_the_peak_forgets_what_was_released() -> None:
    memory.forget_peak()
    before = memory.peak()
    held = np.ones(LARGE, np.uint8)
    reached = memory.peak()
    del held
    after = memory.peak()
    memory.forget_peak()
    assert reached - before > LARGE * 0.9
    assert abs(after - reached) < LARGE * 0.1
    assert reached - memory.peak() > LARGE * 0.9
