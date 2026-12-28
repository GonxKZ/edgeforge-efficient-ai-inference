"""The samples that C++ writes are the ones that Python reads."""

import numpy as np
import pytest

from edgeforge import _measure
from edgeforge.contracts.measurement import SAMPLE, MeasurementClass, SampleSet, Scenario, ScenarioKind


def test_both_languages_use_the_same_88_bytes() -> None:
    assert _measure.SAMPLE == SAMPLE
    assert SAMPLE.itemsize == 88


def test_samples_with_another_layout_are_refused() -> None:
    scenario = Scenario(ScenarioKind.ONE_BY_ONE)
    assert len(SampleSet(MeasurementClass.COMPARISON, scenario, np.zeros(3, SAMPLE)).samples) == 3
    with pytest.raises(TypeError, match="SAMPLE"):
        SampleSet(MeasurementClass.COMPARISON, scenario, np.zeros(3, np.dtype([("request", "<i8")])))
