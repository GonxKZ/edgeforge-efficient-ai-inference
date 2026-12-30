"""An experiment that cannot end well is refused when its file is read."""

import pytest

from edgeforge import serde
from edgeforge.contracts.arrays import Json
from edgeforge.contracts.experiment import ExperimentSpec


def experiment(**changes: Json) -> dict[str, Json]:
    variants = [{"name": name, "family": "synthetic", "preset": "tiny"} for name in ("fp32", "int8")]
    return {"name": "try", "question": "?", "reference": "fp32", "variants": variants, **changes}


def test_the_name_can_have_folders() -> None:
    assert serde.rebuild(ExperimentSpec, experiment(name="series/pruning")).name == "series/pruning"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"name": "../../elsewhere"}, "letters, digits"),
        ({"name": "/root"}, "letters, digits"),
        ({"variants": [{"name": "../x", "family": "f", "preset": "p"}]}, "letters, digits"),
        ({"variants": [{"name": "fp32", "family": "f", "preset": "p"}] * 2}, "its own name"),
        ({"variants": []}, "the reference must be one of them"),
        ({"reference": "fp16"}, "the reference must be one of them"),
        ({"seeds": []}, "at least one seed"),
        ({"seeds": [1, 1]}, "none twice"),
        ({"limit": 0}, "at least one"),
        ({"batch": 0}, "at least one"),
        ({"engines": [{"engine": {"name": "e"}, "device": {"threads": 0}}]}, "at least one thread"),
        ({"engines": [{"engine": {"name": "e"}, "device": {"threads": -1}}]}, "at least one thread"),
        ({"engines": [{"engine": {"name": "e"}, "device": {"index": -1}}]}, "its number is zero or more"),
    ],
)
def test_a_mistake_does_not_wait_for_the_training(change: dict[str, Json], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        serde.rebuild(ExperimentSpec, experiment(**change))
