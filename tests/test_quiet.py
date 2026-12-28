"""Nobody is told what runs here, unless the person says so."""

import os
import subprocess
import sys

import pytest

SWITCHES = ("ORT_DISABLE_TELEMETRY", "OPENVINO_TELEMETRY_OPTOUT", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK")
SHOW = f"import os, edgeforge; print(*(os.environ[name] for name in {SWITCHES}))"


@pytest.mark.parametrize(("given", "found"), [({}, "1 1 1 1"), ({"ORT_DISABLE_TELEMETRY": "0"}, "0 1 1 1")])
def test_the_first_import_turns_telemetry_off(given: dict[str, str], found: str) -> None:
    """Before any library is loaded, because they read the switch only then. What was already said is respected."""
    clean = {name: value for name, value in os.environ.items() if name not in SWITCHES} | given
    shown = subprocess.run((sys.executable, "-c", SHOW), env=clean, capture_output=True, text=True, check=True)
    assert shown.stdout.split() == found.split()
