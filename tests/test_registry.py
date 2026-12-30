"""A component is a folder: whoever adds one edits nothing that others share."""

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

import edgeforge.transforms
from edgeforge import registry
from edgeforge.contracts.plugin import PluginKind

CARD = """
from edgeforge.contracts.plugin import PluginKind, PluginSpec

PLUGIN = PluginSpec(PluginKind.TRANSFORM, "{name}", "For a test", "builtins:dict", {requires})
"""


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """Another place where the registry looks for transforms."""
    monkeypatch.setattr(edgeforge.transforms, "__path__", [*edgeforge.transforms.__path__, str(tmp_path)])
    before = set(sys.modules)
    yield tmp_path
    for name in set(sys.modules) - before:
        del sys.modules[name]


def add(folder: Path, name: str, card: str) -> None:
    (folder / name).mkdir()
    (folder / name / "__init__.py").touch()
    (folder / name / "plugin.py").write_text(card, encoding="utf-8")


def test_a_new_folder_is_found(folder: Path) -> None:
    add(folder, "fake", CARD.format(name="fake", requires=()))
    assert registry.available(PluginKind.TRANSFORM)["fake"] == ()
    assert registry.card(PluginKind.TRANSFORM, "fake").summary == "For a test"
    assert registry.transform("fake") == {}


def test_a_component_says_what_it_lacks(folder: Path) -> None:
    add(folder, "fake", CARD.format(name="fake", requires=("numpy", "a_library_from_the_future")))
    assert registry.available(PluginKind.TRANSFORM)["fake"] == ("a_library_from_the_future",)
    with pytest.raises(registry.PluginError, match="needs a_library_from_the_future, not installed"):
        registry.transform("fake")


@pytest.mark.parametrize("card", ["", CARD.format(name="another", requires=())])
def test_a_card_that_does_not_match_its_folder_is_an_error(folder: Path, card: str) -> None:
    add(folder, "fake", card)
    with pytest.raises(registry.PluginError, match="name 'fake'"):
        registry.catalogue(PluginKind.TRANSFORM)


def test_an_unknown_name_is_answered_with_the_known_ones() -> None:
    with pytest.raises(registry.PluginError, match=r"'magnitud' is not one of the transforms: .*magnitude"):
        registry.transform("magnitud")


def test_reading_the_cards_does_not_import_the_libraries() -> None:
    order = (
        "import sys; from edgeforge import registry; from edgeforge.contracts.plugin import PluginKind; "
        "print([len(registry.catalogue(kind)) > 0 for kind in PluginKind], {'torch', 'onnxruntime'} & set(sys.modules))"
    )
    shown = subprocess.run((sys.executable, "-c", order), capture_output=True, text=True, check=True)
    assert shown.stdout.split("] ")[1].strip() == "set()"
