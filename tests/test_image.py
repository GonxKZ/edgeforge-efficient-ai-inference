"""The image has only the profile for the processor, needs no network or privileges, and answers as the installation."""

import json
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

pytestmark = [pytest.mark.integration, pytest.mark.timeout(1200)]

ROOT = Path(__file__).parents[1]
SPEC = ROOT / "configs/experiments/synthetic.toml"
CLOSED = (
    *("--network", "none", "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges"),
    *("--memory", "3g", "--tmpfs", "/tmp", "--tmpfs", "/home/edgeforge:uid=10001"),  # noqa: S108
)
INSIDE = """
import json, os, shutil
from importlib.metadata import distributions
tools = [name for name in ("pip", "uv", "g++", "cmake") if shutil.which(name)]
packages = {d.name.lower(): d.version for d in distributions()}
print(json.dumps({"user": os.getuid(), "tools": tools, "packages": packages}))
"""


@pytest.fixture(scope="module")
def image() -> str:
    subprocess.run(("docker", "build", "--tag", "edgeforge", str(ROOT)), check=True)
    return "edgeforge"


def run(image: str, *arguments: str, options: Sequence[str] = ()) -> subprocess.CompletedProcess[str]:
    order = ("docker", "run", "--rm", *CLOSED, *options, image, *arguments)
    return subprocess.run(order, capture_output=True, text=True, check=False)


def test_the_example_needs_no_network_or_privileges(image: str) -> None:
    shown = run(image)
    assert shown.returncode == 0, shown.stderr
    assert shown.stdout.count("| accepted |") == 1


def test_there_is_only_what_the_processor_needs(image: str) -> None:
    shown = run(image, "-c", INSIDE, options=("--entrypoint", "python"))
    assert shown.returncode == 0, shown.stderr
    found = json.loads(shown.stdout)
    assert found["user"] == 10001
    assert found["tools"] == []
    assert found["packages"]["torch"].endswith("+cpu")
    assert not [
        name for name in found["packages"] if name.startswith(("cuda", "nvidia", "tensorrt", "onnxruntime-gpu"))
    ]


def test_it_answers_what_the_installation_answers(image: str, tmp_path: Path) -> None:
    program, model, mine = Path(sys.executable).with_name("edgeforge"), tmp_path / "int8", tmp_path / "mine.npz"
    subprocess.run((program, "export", SPEC, "int8", model), check=True)
    subprocess.run((program, "infer", model, model / "reference.npz", mine), check=True)
    folder = ("--volume", f"{tmp_path}:/work", "--user", f"{os.getuid()}:{os.getgid()}")
    shown = run(image, "infer", "/work/int8", "/work/int8/reference.npz", "/work/other.npz", options=folder)
    assert shown.returncode == 0, shown.stderr
    with np.load(mine) as left, np.load(tmp_path / "other.npz") as right:
        assert left.files == right.files == ["logits"]
        np.testing.assert_array_equal(left["logits"], right["logits"])
