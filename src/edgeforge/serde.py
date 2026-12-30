"""JSON and TOML for the contracts. A key that no field expects is an error, never a silent default."""

import hashlib
import json
import tomllib
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import cast

from pydantic import TypeAdapter, ValidationError
from pydantic_core import to_jsonable_python

from edgeforge.contracts.arrays import Json


class Unreadable(ValueError):
    """The document has a key that nobody reads, or a value that does not fit. The message says where."""


def dumps(value: object, *, indent: int | None = 2) -> bytes:
    """Write JSON that `loads` reads. It has no infinity, and a number that is not finite is an error."""
    return json.dumps(to_jsonable_python(value), indent=indent, ensure_ascii=False, allow_nan=False).encode()


def loads[T](kind: type[T], document: bytes) -> T:
    adapter = TypeAdapter(kind)
    try:
        value = adapter.validate_json(document, strict=True)
    except ValidationError as error:
        found = [f"{'.'.join(map(str, e['loc'])) or kind.__name__}: {e['msg']}" for e in error.errors()]
        raise Unreadable("; ".join(found)) from error
    raw = cast(Json, json.loads(document))
    clean = cast(Json, json.loads(adapter.dump_json(value)))
    if extra := sorted(_unknown(raw, clean, "")):
        raise Unreadable(f"{kind.__name__} does not have: {', '.join(extra)}")
    return value


def plain(value: object) -> Json:
    return cast(Json, json.loads(dumps(value, indent=None)))


def rebuild[T](kind: type[T], value: Json) -> T:
    return loads(kind, json.dumps(value, allow_nan=False).encode())


def fingerprint(value: object) -> str:
    """Hash of the canonical JSON: the same content gives the same hash whatever the order of its keys."""
    return hashlib.sha256(json.dumps(plain(value), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load_toml[T](kind: type[T], path: Path) -> T:
    try:
        return rebuild(kind, cast(Json, tomllib.loads(path.read_text(encoding="utf-8"))))
    except (TypeError, ValueError) as error:  # TypeError: a date without quotes, which JSON does not have
        raise Unreadable(f"{path}: {error}") from error


def _unknown(raw: Json, clean: Json, where: str) -> Iterator[str]:
    if isinstance(raw, Mapping) and isinstance(clean, Mapping):
        for key, value in raw.items():
            if key in clean:
                yield from _unknown(value, clean[key], f"{where}{key}.")
            else:
                yield f"{where}{key}"
    elif isinstance(raw, Sequence) and isinstance(clean, Sequence) and not isinstance(raw, str):
        for position, (left, right) in enumerate(zip(raw, clean, strict=True)):
            yield from _unknown(left, right, f"{where}{position}.")
