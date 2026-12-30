"""Every TOML file of the repository is read by somebody, and what it names is there."""

import re
import subprocess
import tomllib
from pathlib import Path

import pytest

from edgeforge import data, registry, serde
from edgeforge.contracts.experiment import ExperimentSpec
from edgeforge.contracts.plugin import PluginKind
from edgeforge.contracts.quality import GatePolicy
from edgeforge.contracts.variant import DeviceKind
from edgeforge.experiment import build

ROOT = Path(__file__).parents[1]
EXPERIMENTS = sorted((ROOT / "configs/experiments").rglob("*.toml"))
POLICIES = sorted((ROOT / "configs/quality").glob("*.toml"))


def name(path: Path) -> str:
    return str(path.relative_to(ROOT))


def test_nobody_forgets_a_file() -> None:
    order = ("git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", "*.toml")
    listed = {ROOT / line for line in subprocess.run(order, capture_output=True, text=True, check=True).stdout.split()}
    families = {path for path in listed if path.match("src/edgeforge/families/*/datasets.toml")}
    assert listed - families == {*EXPERIMENTS, *POLICIES, ROOT / "pyproject.toml"}
    for path in listed:
        tomllib.loads(path.read_text(encoding="utf-8"))
    for path in families:
        assert data.manifest(path.parent.name)


@pytest.mark.parametrize("path", EXPERIMENTS, ids=name)
def test_an_experiment_names_what_exists(path: Path) -> None:
    spec = serde.load_toml(ExperimentSpec, path)
    assert spec.name == name(path).removeprefix("configs/experiments/").removesuffix(".toml")
    for variant in spec.variants:
        build.check(variant, DeviceKind.CPU)
    engines = {target.label for target in spec.engines}
    assert {label for variant in spec.variants for label in variant.engines} <= engines
    for target in spec.engines:
        if target.engine.name != "simulated":
            registry.card(PluginKind.ENGINE, target.engine.name)


@pytest.mark.parametrize("path", POLICIES, ids=name)
def test_a_policy_says_what_can_be_lost(path: Path) -> None:
    policy = serde.load_toml(GatePolicy, path)
    assert policy.family == path.stem
    assert all(0 < suite.equivalent <= suite.acceptable for suite in policy.suites)
    if policy.family in registry.catalogue(PluginKind.FAMILY):
        assert {suite.suite for suite in policy.suites} <= {s.name for s in registry.family(policy.family).info.suites}


def test_everything_is_installed_with_the_same_uv() -> None:
    """Dependabot raises the one of the image and does not see those of the workflows."""
    files = (ROOT / "Dockerfile", *(ROOT / ".github/workflows").glob("*.yml"))
    said = re.compile(r'(?:astral-sh/uv:|UV_VERSION: "|version: ")([\d.]+)')
    assert len({version for path in files for version in said.findall(path.read_text(encoding="utf-8"))}) == 1


def test_the_margins_were_fixed_before_any_result() -> None:
    """They are copied here on purpose: whoever changes one has to say it twice."""
    found = {path.stem: serde.load_toml(GatePolicy, path) for path in POLICIES}
    margins = {
        (family, suite.suite): (suite.equivalent, suite.acceptable, suite.worst_group)
        for family in ("vision", "series", "language")
        for suite in found[family].suites
    }
    assert margins == {
        ("vision", "accuracy"): (0.005, 0.01, 0.05),
        ("series", "mae"): (0.01, 0.02, 0.05),
        ("language", "wikitext-2"): (0.01, 0.03, None),
        ("language", "blimp"): (0.0025, 0.005, None),
    }
    assert found["vision"].baselines == ("majority-class",)
    assert found["series"].baselines == ("weekly-naive", "linear")
    assert found["language"].baselines == ("word-frequency",)
    assert {policy.minimum_sqnr_db for policy in found.values()} == {20.0}
