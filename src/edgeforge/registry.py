"""Find components by folder, so that adding one never edits a shared file."""

import importlib
import pkgutil
from collections.abc import Callable, Mapping
from importlib.util import find_spec
from typing import cast

from edgeforge.contracts.artifact import Step
from edgeforge.contracts.compression import Recipe, Transform
from edgeforge.contracts.engine import Engine
from edgeforge.contracts.family import ModelFamily
from edgeforge.contracts.plugin import PluginKind, PluginSpec


class PluginError(Exception):
    """A component is missing, badly declared, or its library is not installed."""


def modules(package: str) -> dict[str, str]:
    """Return name -> dotted path of every public module or folder inside a package."""
    root = importlib.import_module(package)
    return {m.name: f"{package}.{m.name}" for m in pkgutil.iter_modules(root.__path__) if not m.name.startswith("_")}


def catalogue(kind: PluginKind) -> dict[str, PluginSpec]:
    found: dict[str, PluginSpec] = {}
    for name, path in modules(f"edgeforge.{kind}").items():
        spec: object = getattr(importlib.import_module(f"{path}.plugin"), "PLUGIN", None)
        if not isinstance(spec, PluginSpec) or (spec.kind, spec.name) != (kind, name):
            raise PluginError(f"{path}/plugin.py must define PLUGIN with kind '{kind}' and name '{name}'")
        found[name] = spec
    return found


def missing(spec: PluginSpec) -> tuple[str, ...]:
    return tuple(module for module in spec.requires if find_spec(module) is None)


def available(kind: PluginKind) -> Mapping[str, tuple[str, ...]]:
    """Return name -> modules it still needs; an empty tuple means it can be used here."""
    return {name: missing(spec) for name, spec in catalogue(kind).items()}


def card(kind: PluginKind, name: str) -> PluginSpec:
    known = catalogue(kind)
    if name not in known:
        raise PluginError(f"'{name}' is not one of the {kind}: {', '.join(sorted(known))}")
    return known[name]


def _factory(kind: PluginKind, name: str) -> Callable[..., object]:
    spec = card(kind, name)
    if lacks := missing(spec):
        raise PluginError(f"'{name}' of the {kind} needs {', '.join(lacks)}, not installed in this environment")
    module, _, attribute = spec.target.partition(":")
    return cast(Callable[..., object], getattr(importlib.import_module(module), attribute))


def family(name: str) -> ModelFamily:
    return cast(ModelFamily, _factory(PluginKind.FAMILY, name)())


def transform(name: str) -> Transform:
    return cast(Transform, _factory(PluginKind.TRANSFORM, name)())


def recipe(name: str) -> Recipe:
    return cast(Recipe, _factory(PluginKind.RECIPE, name)())


def engine(step: Step) -> Engine:
    return cast(Engine, _factory(PluginKind.ENGINE, step.name)(step.parameters))
