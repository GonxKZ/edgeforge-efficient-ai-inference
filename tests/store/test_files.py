"""The store gives back what was kept, or refuses."""

import json
import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

from edgeforge.contracts.artifact import Checkpoint
from edgeforge.settings import Folders
from edgeforge.store.files import CorruptFile, keep, open_checkpoint, place, recall, record, remember


def test_an_item_comes_back_from_the_folder_with_its_name(untrained: Checkpoint, folders: Folders) -> None:
    kept = keep(untrained, folders.store)
    assert kept.root == folders.store / untrained.sha256
    assert open_checkpoint(kept.root) == kept
    assert keep(untrained, folders.store) == kept
    assert [path.name for path in folders.store.iterdir()] == [untrained.sha256]


def change_a_weight(root: Path) -> None:
    path = root / "weights.safetensors"
    path.write_bytes(path.read_bytes()[:-1] + b"\x7f")


def change_a_weight_and_its_hash(root: Path) -> None:
    change_a_weight(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    manifest["files"][0]["sha256"] = record(root, "weights.safetensors").sha256
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def hide_that_it_was_retrained(root: Path) -> None:
    text = (root / "manifest.json").read_text(encoding="utf-8")
    (root / "manifest.json").write_text(text.replace("same_model", "different_model"), encoding="utf-8")


def lose_a_file(root: Path) -> None:
    (root / "weights.safetensors").unlink()


@pytest.mark.parametrize(
    "touch", [change_a_weight, change_a_weight_and_its_hash, hide_that_it_was_retrained, lose_a_file]
)
def test_a_touched_store_is_refused(untrained: Checkpoint, folders: Folders, touch: Callable[[Path], None]) -> None:
    kept = remember(folders.store, "key", keep(untrained, folders.store))
    touch(kept.root)
    with pytest.raises(CorruptFile, match="does not match"):
        open_checkpoint(kept.root)
    with pytest.raises(CorruptFile, match="does not match"):
        recall(folders.store, "key", Checkpoint)


def leave_a_file(root: Path) -> None:
    (root / "more.bin").write_bytes(b"other weights")


def leave_a_file_below(root: Path) -> None:
    (root / "deep").mkdir()
    (root / "deep" / "more.bin").write_bytes(b"other weights")


def leave_a_link(root: Path) -> None:
    (root / "more").symlink_to(root.parent)


@pytest.mark.parametrize("leave", [leave_a_file, leave_a_file_below, leave_a_link])
def test_a_file_that_the_manifest_does_not_name_is_refused(
    untrained: Checkpoint, folders: Folders, leave: Callable[[Path], None]
) -> None:
    """An ONNX file can say that its weights are in another one, and they would change without changing any hash."""
    kept = keep(untrained, folders.store)
    leave(kept.root)
    with pytest.raises(CorruptFile, match=r"^(deep/)?more(\.bin)? is not in the manifest"):
        open_checkpoint(kept.root)


def test_a_folder_that_cannot_be_looked_into_is_refused(untrained: Checkpoint, folders: Folders) -> None:
    """A file inside can still be opened by its name."""
    kept = keep(untrained, folders.store)
    leave_a_file_below(kept.root)
    (kept.root / "deep").chmod(0o300)
    try:
        with pytest.raises((PermissionError, CorruptFile), match="deep"):  # nothing stops root from looking
            open_checkpoint(kept.root)
    finally:
        (kept.root / "deep").chmod(0o700)


def test_a_manifest_cannot_point_outside(untrained: Checkpoint, folders: Folders) -> None:
    kept = keep(untrained, folders.store)
    text = (kept.root / "manifest.json").read_text(encoding="utf-8")
    (kept.root / "manifest.json").write_text(text.replace('"weights.', '"../weights.'), encoding="utf-8")
    with pytest.raises(CorruptFile, match="leaves its folder"):
        open_checkpoint(kept.root)


@pytest.mark.parametrize("size", [0, 40])
def test_a_manifest_that_was_cut_says_what_to_delete(untrained: Checkpoint, folders: Folders, size: int) -> None:
    kept = remember(folders.store, "key", keep(untrained, folders.store))
    with (kept.root / "manifest.json").open("rb+") as stream:
        stream.truncate(size)
    with pytest.raises(CorruptFile, match=f"delete {kept.root} to build it again"):
        recall(folders.store, "key", Checkpoint)


def test_nobody_is_told_to_delete_a_folder_that_the_store_did_not_make(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text('{"name": "a web page"}', encoding="utf-8")
    with pytest.raises(CorruptFile, match=r"manifest\.json cannot be read") as refused:
        open_checkpoint(tmp_path)
    assert "to build it again" not in str(refused.value)


def test_what_was_built_once_is_found_by_its_key(untrained: Checkpoint, folders: Folders) -> None:
    assert recall(folders.store, "key", Checkpoint) is None
    kept = remember(folders.store, "key", keep(untrained, folders.store))
    assert recall(folders.store, "key", Checkpoint) == kept
    shutil.rmtree(kept.root)
    assert recall(folders.store, "key", Checkpoint) is None


@pytest.mark.parametrize("name", ["../../elsewhere", "", "A" * 64, "a" * 63])
def test_only_a_hash_is_a_place_in_the_store(folders: Folders, name: str) -> None:
    with pytest.raises(ValueError, match="not a SHA-256"):
        place(folders.store, name)


@pytest.mark.parametrize(
    "note", [b"", b"../../elsewhere", b"a" * 63, b"\xff" * 64], ids=["empty", "way", "cut", "bytes"]
)
def test_a_note_that_is_not_a_hash_counts_as_none(untrained: Checkpoint, folders: Folders, note: bytes) -> None:
    """A power cut can leave it empty. What it said is built again, and the note is written again."""
    kept = remember(folders.store, "key", keep(untrained, folders.store))
    (folders.store / "keys" / "key").write_bytes(note)
    assert recall(folders.store, "key", Checkpoint) is None
    remember(folders.store, "key", kept)
    assert recall(folders.store, "key", Checkpoint) == kept


def test_a_full_disk_leaves_nothing_behind(
    untrained: Checkpoint, folders: Folders, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(source: Path, target: Path) -> None:
        target.write_bytes(b"half")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(shutil, "copy2", full)
    with pytest.raises(OSError, match="No space left"):
        keep(untrained, folders.store)
    assert list(folders.store.iterdir()) == []


def test_two_processes_can_keep_the_same_item(
    untrained: Checkpoint, folders: Folders, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = shutil.copy2

    def slow(source: Path, target: Path) -> None:
        """While this one copies, the other one starts and ends."""
        monkeypatch.setattr(shutil, "copy2", copy)
        keep(untrained, folders.store)
        copy(source, target)

    monkeypatch.setattr(shutil, "copy2", slow)
    assert open_checkpoint(keep(untrained, folders.store).root).sha256 == untrained.sha256
    assert [path.name for path in folders.store.iterdir()] == [untrained.sha256]
