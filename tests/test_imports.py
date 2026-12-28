"""Who can import whom, as `docs/arquitectura.md` says. Lazy imports count; those for the type checker do not."""

import ast
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest

import edgeforge

ROOT = Path(edgeforge.__file__).parent
MODULES = {path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8") for path in ROOT.rglob("*.py")}
COMPONENTS = ("engines", "families", "recipes", "transforms")


def _only_for_types(node: ast.AST) -> bool:
    return isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING"


def imported(source: str) -> set[str]:
    """Name everything that a file imports, down to the last name: `edgeforge.store.files.keep`."""

    def walk(node: ast.AST) -> Iterator[str]:
        for child in ast.iter_child_nodes(node):
            if _only_for_types(child):
                continue
            if isinstance(child, ast.Import):
                yield from (alias.name for alias in child.names)
            elif isinstance(child, ast.ImportFrom):
                yield from (f"{child.module}.{alias.name}" for alias in child.names)
            else:
                yield from walk(child)

    return set(walk(ast.parse(source)))


def breaks(path: str, source: str) -> list[str]:
    """Say which imports of a file are not allowed where it is."""
    package, _, rest = path.partition("/")
    component = rest.partition("/")[0]
    wrong: list[str] = []
    for name in sorted(imported(source)):
        library, _, inner = name.partition(".")
        target, _, other = inner.partition(".") if library == "edgeforge" else ("", "", "")
        other = other.partition(".")[0]
        by_folder = package in COMPONENTS and component != "__init__.py"
        if (
            (package == "contracts" and target != "contracts" and library not in {*sys.stdlib_module_names, "numpy"})
            or (package in ("quality", "measure", "worker") and library == "torch")
            or (package == "engines" and library == "torch" and component not in ("pytorch", "tensorrt"))
            or (package == "engines" and target in ("families", "recipes", "transforms", "experiment", "worker"))
            or (package == "quality" and target in (*COMPONENTS, "store", "worker", "export", "quantize"))
            or (
                by_folder
                and target == package
                and other != component
                and (component[:4], other) != ("onnx", "onnx_float")
            )
        ):
            wrong.append(name)
    return wrong


@pytest.mark.parametrize("path", MODULES)
def test_every_file_imports_only_what_it_can(path: str) -> None:
    assert breaks(path, MODULES[path]) == []


@pytest.mark.parametrize(
    ("path", "line"),
    [
        ("contracts/engine.py", "import torch"),
        ("contracts/engine.py", "from edgeforge import serde"),
        ("quality/gate.py", "from edgeforge.families.synthetic import family"),
        ("worker/client.py", "def late():\n    import torch"),
        ("engines/openvino/engine.py", "from torch import nn"),
        ("engines/openvino/engine.py", "from edgeforge.recipes.onnx_float import recipe"),
        ("engines/openvino/engine.py", "from edgeforge.engines.onnxruntime.engine import OrtEngine"),
        ("families/vision/family.py", "from edgeforge.families.synthetic.family import examples"),
        ("recipes/torchao/recipe.py", "from edgeforge.recipes.onnx_static import recipe"),
        ("recipes/onnx_half/recipe.py", "from edgeforge.recipes.onnx_static import recipe"),
    ],
)
def test_the_rules_find_what_they_look_for(path: str, line: str) -> None:
    assert len(breaks(path, line)) == 1


@pytest.mark.parametrize(
    ("path", "line"),
    [
        ("contracts/family.py", "if TYPE_CHECKING:\n    import torch"),
        ("engines/pytorch/engine.py", "import torch"),
        ("recipes/onnx_half/recipe.py", "from edgeforge.recipes.onnx_float.recipe import OnnxFloat"),
        ("engines/onnxruntime/engine.py", "from edgeforge.engines.onnxruntime.kernels import INTEGER"),
        ("families/vision/network.py", "import torch"),
    ],
)
def test_the_rules_leave_the_rest_alone(path: str, line: str) -> None:
    assert breaks(path, line) == []
