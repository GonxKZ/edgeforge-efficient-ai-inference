"""Checkpoints and artifacts live in folders named after their hash; opening one checks every byte."""

import hashlib
import re
import shutil
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

from edgeforge import serde
from edgeforge.contracts.artifact import Artifact, Checkpoint, FileRecord

SHA256 = re.compile(r"[0-9a-f]{64}")


class CorruptFile(Exception):
    """What is stored is not what its name or its manifest say. Without the folder, it is built again."""


def place(store: Path, sha256: str) -> Path:
    """Return the folder of an item. Anything that is not a hash could be the way to another place."""
    if not SHA256.fullmatch(sha256):
        raise ValueError(f"'{sha256}' is not a SHA-256")
    return store / sha256


def record(root: Path, path: str) -> FileRecord:
    with (root / path).open("rb") as stream:
        return FileRecord(path, (root / path).stat().st_size, hashlib.file_digest(stream, "sha256").hexdigest())


def copy[T: (Artifact, Checkpoint)](item: T, folder: Path) -> T:
    """Copy an item with its manifest to a folder that is new or empty: it appears whole or not at all."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    partial = folder.parent / f".{uuid4().hex}"
    try:
        for known in item.files:
            (partial / known.path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item.root / known.path, partial / known.path)
        (partial / "manifest.json").write_bytes(serde.dumps(replace(item, root=Path())))
        partial.rename(folder)
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    return replace(item, root=folder)


def keep[T: (Artifact, Checkpoint)](item: T, store: Path) -> T:
    """Copy a finished folder into the store and return the item that points to its new place."""
    target = place(store, item.sha256)
    if not target.exists():
        try:
            return copy(item, target)
        except OSError:
            if not target.exists():  # if it does, another process has just kept the same
                raise
    return replace(item, root=target)


def remember[T: (Artifact, Checkpoint)](store: Path, key: str, item: T) -> T:
    """Note that this way of building gave that item, so that the next run does not build it again."""
    notes = store / "keys"
    notes.mkdir(parents=True, exist_ok=True)
    partial = notes / f".{uuid4().hex}"
    partial.write_text(item.sha256, encoding="utf-8")
    partial.rename(notes / key)
    return item


def recall[T: (Artifact, Checkpoint)](store: Path, key: str, kind: type[T]) -> T | None:
    """Return what was built like this, or None. A note that a power cut left empty says as much as no note."""
    note = store / "keys" / key
    found = note.read_text(encoding="utf-8", errors="replace") if note.exists() else ""
    if not SHA256.fullmatch(found) or not (store / found).exists():  # somebody deleted the item and left the note
        return None
    return _open(kind, store / found)


def _inside(root: Path) -> set[Path]:
    """List every file of a folder and of those below it. A link is one more file, wherever it leads."""

    def stop(error: OSError) -> None:
        raise error  # what cannot be listed can still be opened by its name

    return {(folder / name).relative_to(root) for folder, _, names in root.walk(on_error=stop) for name in names}


def _open[T: (Artifact, Checkpoint)](kind: type[T], root: Path) -> T:
    mine = SHA256.fullmatch(root.name) is not None
    try:
        item = serde.loads(kind, (root / "manifest.json").read_bytes())
    except serde.Unreadable as error:
        advice = f"; delete {root} to build it again" if mine else ""  # the folder could be of something else
        raise CorruptFile(f"{root / 'manifest.json'} cannot be read: {error}{advice}") from error
    for known in item.files:
        if not (root / known.path).is_file() or record(root, known.path) != known:
            raise CorruptFile(f"{known.path} does not match its hash; delete {root} to build it again")
    if mine and item.sha256 != root.name:
        raise CorruptFile(f"the manifest does not match the name of its folder; delete {root} to build it again")
    if extra := _inside(root) - {Path("manifest.json"), *(Path(known.path) for known in item.files)}:
        raise CorruptFile(f"{min(extra)} is not in the manifest, and the model could read it: take it out of {root}")
    return replace(item, root=root)


def open_artifact(root: Path) -> Artifact:
    return _open(Artifact, root)


def open_checkpoint(root: Path) -> Checkpoint:
    return _open(Checkpoint, root)
