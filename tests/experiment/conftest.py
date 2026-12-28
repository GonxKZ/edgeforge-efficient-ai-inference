"""The example of the repository, which these tests change in one thing at a time."""

from pathlib import Path

import pytest

from edgeforge import serde
from edgeforge.contracts.experiment import ExperimentSpec
from edgeforge.contracts.quality import GatePolicy

CONFIGS = Path(__file__).parents[2] / "configs"


@pytest.fixture
def spec() -> ExperimentSpec:
    return serde.load_toml(ExperimentSpec, CONFIGS / "experiments/synthetic.toml")


@pytest.fixture
def policy() -> GatePolicy:
    return serde.load_toml(GatePolicy, CONFIGS / "quality/synthetic.toml")
