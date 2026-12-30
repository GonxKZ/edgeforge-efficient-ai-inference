"""The native stopwatch, called from Python."""

import threading
import time

import pytest

from edgeforge import _measure


def test_each_request_is_answered_once_and_timed() -> None:
    seen: list[int] = []
    samples = _measure.run_closed(lambda request, client: seen.append(request), 50, reference_loop=True)
    assert samples.dtype == _measure.SAMPLE
    assert seen == list(range(50)) == samples["request"].tolist()
    assert (samples["finished_ns"] >= samples["started_ns"]).all()
    assert (samples["reference_ns"] > 0).all()


def test_clients_wait_at_the_same_time() -> None:
    """The GIL is held only inside the call, so four clients that sleep do not queue."""
    together = threading.Barrier(4, timeout=30)
    samples = _measure.run_closed(lambda request, client: together.wait(), 4, clients=4)
    assert sorted(samples["client"].tolist()) == [0, 1, 2, 3]


def test_sleeping_costs_wall_time_and_not_cpu_time() -> None:
    sample = _measure.run_closed(lambda request, client: time.sleep(0.05), 1)[0]
    assert sample["finished_ns"] - sample["started_ns"] >= 50_000_000
    assert sample["thread_cpu_ns"] < 25_000_000


def test_an_exception_of_the_service_reaches_the_caller() -> None:
    def broken(request: int, client: int) -> None:
        raise LookupError(f"request {request}")

    with pytest.raises(LookupError, match="request 0"):
        _measure.run_closed(broken, 10)


def test_a_plan_that_makes_no_sense_is_refused() -> None:
    assert len(_measure.run_closed(lambda request, client: None, 0)) == 0
    with pytest.raises(ValueError, match="negative"):
        _measure.run_closed(lambda request, client: None, -1)
    with pytest.raises(ValueError, match="at least one client"):
        _measure.run_closed(lambda request, client: None, 1, clients=0)
