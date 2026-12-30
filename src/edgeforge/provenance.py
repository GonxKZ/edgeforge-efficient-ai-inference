"""What, with which versions and on which machine: enough to repeat a result and nothing personal."""

import os
import platform
import re
import subprocess
import sys
import time
from collections.abc import Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from edgeforge.contracts.artifact import Provenance

PACKAGES = ("edgeforge", "numpy", "torch", "torchao", "onnx", "onnxruntime", "onnxruntime-gpu", "openvino", "tensorrt")
CODE = (":/src", ":/native", ":/cmake", ":/CMakeLists.txt", ":/pyproject.toml", ":/uv.lock")

# The name of a folder can have spaces, and the sentence can have another slash after the path: "/a b/c.onnx and/or".
# What looks like a file ends the path. `++` never goes back to try again, or a long message would take forever.
_WORD = r"(?:[^\s/:'\"]|(?<=\w)'(?=\w))++"
_FILE = r"[^\s/]*\.[A-Za-z]\w*+[^\w\s/]*\s"
_FOLDERS = rf"(?:(?:(?!{_FILE}){_WORD} ++)*+(?!~/){_WORD}/++)+"
_OUTSIDE = re.compile(rf"(?P<url>\b(?!file:)\w+://[^\s/]\S*)|(?<![\w.~/])(?:file://[^\s/]*)?~?/++{_FOLDERS}")


def _git(*arguments: str) -> str | None:
    """Ask the repository of this file, which is not always the one of the folder where the order is given."""
    here = ("git", "-C", str(Path(__file__).parent))
    try:
        return subprocess.run((*here, *arguments), capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _commit() -> tuple[str, bool]:
    """Say which code this is and whether somebody has changed it since. Results that appear meanwhile do not count."""
    if _git("ls-files", "--error-unmatch", Path(__file__).name) is None:  # installed from a wheel: no commit knows it
        return "unknown", False
    return _git("rev-parse", "HEAD") or "unknown", bool(_git("status", "--porcelain", "--", *CODE))


def _processor() -> str:
    lines = Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
    return next((line.partition(":")[2].strip() for line in lines if line.startswith("model name")), platform.machine())


def _hardware() -> dict[str, str]:
    """Processor, memory, system and, if there is one, the NVIDIA card with its driver."""
    pages = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    found = {"processor": _processor(), "memory_gb": f"{pages / 1e9:.0f}", "system": platform.release()}
    cards = sorted(Path("/proc/driver/nvidia/gpus").glob("*/information"))
    names = [
        line.partition(":")[2].strip()
        for card in cards
        for line in card.read_text(encoding="utf-8").splitlines()
        if line.startswith("Model")
    ]
    driver = Path("/sys/module/nvidia/version")
    return found | (
        {"gpu": ", ".join(names), "driver": driver.read_text(encoding="utf-8").strip()}
        if names and driver.exists()
        else {}
    )


def public(text: str) -> str:
    """Take out what tells whose computer this is: a path out of the working folder keeps only its last name."""
    for folder, shown in ((Path.cwd(), "."), (Path.home(), "~")):
        if len(folder.parts) > 1:
            text = re.sub(rf"{re.escape(str(folder))}(?![\w.-])", shown, text)
    return _OUTSIDE.sub(lambda found: found["url"] or "", text)


def _argument(argument: str) -> str:
    """Write a path as it is seen from the working folder, and only its name if it is anywhere else."""
    option, sign, value = argument.rpartition("=")
    if "/" not in value or "://" in value:
        return public(argument)
    path, here = Path(value).resolve(), Path.cwd()
    inside = len(here.parts) > 1 and path.is_relative_to(here)  # a timer gives its orders from the root of the disk
    return f"{option}{sign}{path.relative_to(here) if inside else path.name}"


def versions() -> dict[str, str]:
    found = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            continue
    return found


def stamp(
    *,
    started: float,
    config_sha256: str = "",
    data: Mapping[str, str] | None = None,
    parents: tuple[str, ...] = (),
    seeds: tuple[int, ...] = (),
) -> Provenance:
    commit, dirty = _commit()
    return Provenance(
        command=("edgeforge", *(_argument(argument) for argument in sys.argv[1:])),
        commit=commit,
        dirty=dirty,
        config_sha256=config_sha256,
        seeds=seeds,
        data=dict(data or {}),
        parents=parents,
        versions=versions(),
        hardware=_hardware(),
        started_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started)),
        duration_s=round(time.time() - started, 3),
    )
