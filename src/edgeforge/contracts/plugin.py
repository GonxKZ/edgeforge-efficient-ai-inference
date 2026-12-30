"""The card that every component folder shows. Reading it must not import the library behind it."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum

from edgeforge.contracts.arrays import Json


class PluginKind(StrEnum):
    ENGINE = "engines"
    FAMILY = "families"
    TRANSFORM = "transforms"
    RECIPE = "recipes"


@dataclass(frozen=True, slots=True)
class PluginSpec:
    kind: PluginKind
    name: str  # same as its folder
    summary: str
    target: str  # "edgeforge.engines.onnxruntime.engine:create"
    requires: tuple[str, ...] = ()  # modules that must be importable
    compiles: bool = False  # an engine that turns the file into one for this machine, in a process of its own
    revision: int = 1  # raise it when the same request must give another file, or the store will return the old one
    # What a variant that uses it (or, for an engine, its entry in `engines`) says in an experiment, besides its
    # name, family and preset. The contract tests run it with every family that the component does not refuse.
    example: Mapping[str, Json] = field(default_factory=dict[str, Json])
