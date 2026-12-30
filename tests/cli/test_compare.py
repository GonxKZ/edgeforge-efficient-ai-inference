"""One whole comparison from the terminal, in the folders of a made-up person."""

import getpass
import os
import subprocess
import sys
import zipfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from edgeforge import results
from edgeforge.contracts.engine import CellRecord
from edgeforge.contracts.quality import GateDecision
from edgeforge.settings import Folders
from edgeforge.store.files import open_artifact
from edgeforge.worker.operations.fidelity import compare as fidelity

REPOSITORY = Path(__file__).parents[2]
SPEC, POLICY = REPOSITORY / "configs/experiments/synthetic.toml", REPOSITORY / "configs/quality/synthetic.toml"
SWITCHES = ("ORT_DISABLE_TELEMETRY", "OPENVINO_TELEMETRY_OPTOUT", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK")
WHO = "somebody-with-a-name"


@dataclass(frozen=True, slots=True)
class Compared:
    root: Path
    code: int
    out: str
    err: str

    @property
    def records(self) -> Path:
        return self.root / "project/results/synthetic"


@pytest.fixture(scope="module")
def compared(session_store: Path, tmp_path_factory: pytest.TempPathFactory) -> Compared:
    root = tmp_path_factory.mktemp("person")
    for name in (WHO, "temporary", "project"):
        (root / name).mkdir()
    clean = {name: value for name, value in os.environ.items() if name not in SWITCHES}
    person = {"HOME": str(root / WHO), "USER": WHO, "LOGNAME": WHO, "TMPDIR": str(root / "temporary")}
    folders = {"EDGEFORGE_STORE": str(session_store), "EDGEFORGE_RESULTS": "results"}
    order = (Path(sys.executable).with_name("edgeforge"), "compare", SPEC, POLICY)
    shown = subprocess.run(
        order, cwd=root / "project", env={**clean, **person, **folders}, capture_output=True, text=True, check=False
    )
    return Compared(root, shown.returncode, shown.stdout, shown.stderr)


def test_the_table_says_which_kernels_ran_and_what_is_lost(compared: Compared) -> None:
    assert (compared.code, "Error" in compared.err) == (0, False), compared.err
    rows = [line for line in compared.out.splitlines() if line.startswith("| int8 ")]
    assert len(rows) == 1
    assert "native: 1 QGemm[int8], 2 QLinearConv[int8]" in rows[0]
    loss = results.load(compared.records, "decisions", GateDecision)[0].checks[0].loss
    assert f"| {loss.value:+.4f} [{loss.lower:+.4f}, {loss.upper:+.4f}] |" in rows[0]
    assert rows[0].endswith("| accepted |")
    assert "Made-up sample data" in compared.out
    assert (compared.records / "report.md").read_text(encoding="utf-8") + "\n" == compared.out


def test_nothing_is_left_in_the_temporary_folder(compared: Compared) -> None:
    """ONNX Runtime writes there its profiles and, if its telemetry is on, a file for each session."""
    assert list((compared.root / "temporary").iterdir()) == []


def contents(folder: Path) -> Iterator[tuple[Path, bytes]]:
    for path in folder.rglob("*"):
        if path.is_file():
            yield path, path.read_bytes()
            if zipfile.is_zipfile(path):
                with zipfile.ZipFile(path) as packed:
                    yield from ((path, packed.read(name)) for name in packed.namelist())


def test_the_records_say_nothing_about_who_made_them(compared: Compared, session_store: Path) -> None:
    user = getpass.getuser()
    secrets = (WHO, str(compared.root), str(REPOSITORY), str(session_store), str(Path.home()), f"/{user}/", f"-{user}/")
    seen = 0
    for folder in (compared.records, session_store):
        for path, content in contents(folder):
            seen += 1
            for secret in secrets:
                assert secret.encode() not in content, path
                assert secret.encode("utf-32-le") not in content, path  # how NumPy writes a text
    assert seen > 10
    command = results.load(compared.records, "cells", CellRecord)[0].provenance.command
    assert command == ("edgeforge", "compare", "synthetic.toml", "synthetic.toml")


def test_export_and_infer_give_what_the_worker_gave(
    edgeforge: Callable[..., Any], compared: Compared, shared: Folders, tmp_path: Path
) -> None:
    for row in results.load(compared.records, "cells", CellRecord):
        folder, answers = tmp_path / row.cell.variant, tmp_path / f"{row.cell.variant}-answers"
        shown = edgeforge("export", SPEC, row.cell.variant, folder)
        assert shown.code == 0, shown.err
        assert row.cell.artifact in shown.out
        exported = open_artifact(folder)
        assert exported.sha256 == row.cell.artifact

        shown = edgeforge("infer", folder, folder / "reference.npz", answers)
        assert (shown.code, shown.out) == (0, "logits: float32[16, 4]\n"), shown.err
        with np.load(answers, allow_pickle=False) as stored:
            assert fidelity(exported, lambda _, given=dict(stored): given, batch=16) == row.fidelity
    assert not shared.results.exists()
