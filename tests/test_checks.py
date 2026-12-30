"""The checks themselves: one that cannot read what it has to look at fails."""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
WORKFLOWS = {path.name: path.read_text(encoding="utf-8") for path in (ROOT / ".github/workflows").glob("*.yml")}
CLEAN = '{"runs": [{"results": []}]}'
FOUND = '{"runs": [{"results": [{"ruleId": "py/path-injection", "message": {"text": "Nobody checks this path"}}]}]}'


def make(target: str, folder: Path) -> subprocess.CompletedProcess[str]:
    """Give an order of the Makefile in another folder, where the reports of CodeQL also are."""
    order = ("make", "--silent", "--file", str(ROOT / "Makefile"), target)
    given = os.environ | {"RESULTS": str(folder)}
    return subprocess.run(order, cwd=folder, env=given, capture_output=True, text=True, check=False)


@pytest.mark.parametrize(
    ("reports", "passes"),
    [
        ([CLEAN], True),
        ([CLEAN, CLEAN], True),
        ([FOUND], False),
        ([CLEAN[:-5]], False),
        ([""], False),
        ([], False),
        (["{}"], False),
        (['{"runs": []}'], False),
        (['{"runs": [{}]}'], False),
        (["", CLEAN], False),
    ],
    ids=["clean", "two", "finding", "cut", "empty", "none", "other", "no run", "no results", "one of them empty"],
)
def test_codeql_passes_only_when_every_report_says_so(tmp_path: Path, reports: list[str], passes: bool) -> None:
    """A report that is cut, empty or missing says nothing about the code, and jq does not mind an empty file."""
    if shutil.which("jq") is None:
        pytest.skip("jq is not installed")
    for number, report in enumerate(reports):
        (tmp_path / f"{number}.sarif").write_text(report, encoding="utf-8")
    done = make("findings", tmp_path)
    assert (done.returncode == 0) is passes, done.stderr
    assert ("Nobody checks this path" in done.stdout) is (FOUND in reports)


def test_the_workflow_gives_the_order_that_is_tested_here() -> None:
    assert "steps.analyze.outputs.sarif-output }}\n        run: make findings\n" in WORKFLOWS["security.yml"]


@pytest.mark.parametrize("name", sorted(WORKFLOWS))
def test_a_step_fails_with_any_part_of_a_pipe(name: str) -> None:
    """GitHub gives bash no `pipefail` unless somebody names it."""
    assert re.findall(r"^( *)shell: (\S+)", WORKFLOWS[name], re.MULTILINE) == [("    ", "bash")]
    assert "\ndefaults:\n  run:\n    shell: bash" in WORKFLOWS[name]


@pytest.mark.parametrize(
    ("text", "passes"),
    [
        ("```bash\ntrue\n```\n", True),
        ("```bash\nfalse\ntrue\n```\n", False),
        ("```sh\ntrue\n```\n", False),
        ("", False),
        (None, False),
    ],
    ids=["an order", "one that fails", "no order", "nothing", "no file"],
)
def test_the_orders_of_the_readme_are_given_and_there_are_some(tmp_path: Path, text: str | None, passes: bool) -> None:
    if text is not None:
        (tmp_path / "README.md").write_text(text, encoding="utf-8")
    done = make("readme", tmp_path)
    assert (done.returncode == 0) is passes, done.stderr
