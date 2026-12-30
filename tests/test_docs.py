"""What the documents name is there: files, diagrams, orders, measures. The CI also runs the orders of README.md."""

import json
import re
import subprocess
from pathlib import Path

import pytest

import edgeforge
from edgeforge import serde
from edgeforge.contracts.quality import GatePolicy
from edgeforge.experiment.report import HEADER
from edgeforge.registry import modules

ROOT = Path(__file__).parents[1]
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
BLOCK = re.compile(r"^```(?:bash|sh)\n(.*?)^```$", re.MULTILINE | re.DOTALL)
NAMED = re.compile(r"`((?:\.github|cmake|configs|docs|native|src|tests)/[^`\s<>*{}]*)`")


def listed(pattern: str) -> list[Path]:
    order = ("git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard", pattern)
    names = subprocess.run(order, capture_output=True, text=True, check=True).stdout.splitlines()
    return [ROOT / name for name in names if (ROOT / name).exists()]


DOCUMENTS = {path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8") for path in listed("*.md")}


def anchors(text: str) -> set[str]:
    """The name that GitHub gives to each heading."""
    titles = re.findall(r"^#+ (.+)$", re.sub(r"^```.*?^```$", "", text, flags=re.MULTILINE | re.DOTALL), re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}


@pytest.mark.parametrize("name", DOCUMENTS)
def test_every_link_leads_somewhere(name: str) -> None:
    for link in LINK.findall(DOCUMENTS[name]):
        if link.startswith("https://"):
            continue
        path, _, anchor = link.partition("#")
        target = ((ROOT / name).parent / path).resolve() if path else ROOT / name
        assert target.is_relative_to(ROOT), link
        assert target.exists(), link
        if anchor:
            assert anchor in anchors(target.read_text(encoding="utf-8")), link


@pytest.mark.parametrize("name", DOCUMENTS)
def test_every_file_that_is_named_exists(name: str) -> None:
    assert [path for path in NAMED.findall(DOCUMENTS[name]) if not (ROOT / path).exists()] == []


def test_every_diagram_keeps_its_source_and_is_shown() -> None:
    drawn = {path.stem for path in listed("docs/diagramas/*.svg")}
    sources = {path.name.split(".")[0]: path for path in listed("docs/diagramas/*.json")}
    assert drawn == set(sources)
    for name, path in sources.items():
        assert path.name == f"{name}.{json.loads(path.read_text(encoding='utf-8'))['diagram_type']}.json"
        assert any(f"diagramas/{name}.svg)" in text for text in DOCUMENTS.values()), name


@pytest.mark.parametrize("name", DOCUMENTS)
def test_every_order_exists(name: str) -> None:
    orders = "\n".join(BLOCK.findall(DOCUMENTS[name]))
    targets = re.findall(r"^([a-z]+):", (ROOT / "Makefile").read_text(encoding="utf-8"), re.MULTILINE)
    assert set(re.findall(r"\bedgeforge ([a-z]+)\b", orders)) <= set(modules("edgeforge.cli.commands"))
    assert set(re.findall(r"^make ([a-z]+)", orders, re.MULTILINE)) <= set(targets)


def test_the_readme_shows_the_table_of_the_program() -> None:
    assert f"| {' | '.join(HEADER)} |" in DOCUMENTS["README.md"]


def test_the_readme_names_every_switch_of_the_telemetry() -> None:
    switches = re.findall(r'"([A-Z_]+)"', Path(edgeforge.__file__).read_text(encoding="utf-8"))
    assert len(switches) == 4
    assert [name for name in switches if f"`{name}`" not in DOCUMENTS["README.md"]] == []


def test_the_method_explains_every_measure_and_every_hypothesis() -> None:
    text = DOCUMENTS["docs/metodologia.md"]
    for family in ("vision", "series", "language"):
        policy = serde.load_toml(GatePolicy, ROOT / f"configs/quality/{family}.toml")
        for name in (*(suite.suite for suite in policy.suites), *policy.baselines):
            assert f"`{name}`" in text
    assert re.findall(r"^\| H(\d+) \|", text, re.MULTILINE) == [str(number) for number in range(1, 16)]


def test_every_decision_has_its_own_number() -> None:
    names = [path.name for path in listed("docs/adr/*.md")]
    assert all(re.fullmatch(r"\d{4}-[a-z0-9-]+\.md", name) for name in names)
    assert len({name[:4] for name in names}) == len(names) > 0
