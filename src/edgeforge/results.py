"""Light records that go into Git: one folder per experiment, one JSON file per kind of record."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from edgeforge import serde
from edgeforge.contracts.arrays import Json


def save(folder: Path, name: str, items: Sequence[object]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}.json"
    path.write_text(json.dumps([serde.plain(item) for item in items], indent=1) + "\n", encoding="utf-8")
    return path


def load[T](folder: Path, name: str, kind: type[T]) -> tuple[T, ...]:
    path = folder / f"{name}.json"
    if not path.exists():
        return ()
    try:
        return tuple(serde.rebuild(kind, item) for item in cast(list[Json], json.loads(path.read_bytes())))
    except ValueError as error:
        raise serde.Unreadable(f"{path}: {error}") from error
