"""The card that every component folder shows. Reading it must not import the library behind it."""

from dataclasses import dataclass
from enum import StrEnum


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
