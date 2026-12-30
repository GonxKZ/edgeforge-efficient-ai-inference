"""Downloads: only what the manifest says, only by https and only inside its folder."""

import hashlib
import io
import urllib.error
from dataclasses import replace
from pathlib import Path

import pytest

from edgeforge import data
from edgeforge.data import Dataset, DatasetMissing, RemoteFile
from edgeforge.settings import Folders

CONTENT = b"one, two, three\n" * 100
FILE = RemoteFile("part/a.csv", "https://example.org/a.csv", len(CONTENT), hashlib.sha256(CONTENT).hexdigest())
DATASET = Dataset("models/toy", "CC-BY-4.0", "https://example.org", "Somebody, 2026", (FILE,))


class Server:
    """It answers the same to every address, and counts."""

    def __init__(self, content: bytes) -> None:
        self.content, self.asked = content, list[str]()

    def open(self, url: str, timeout: float) -> io.BytesIO:
        self.asked.append(url)
        return io.BytesIO(self.content)


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Server:
    found = Server(CONTENT)
    monkeypatch.setattr(data, "_opener", lambda: found)
    return found


@pytest.fixture
def declared(monkeypatch: pytest.MonkeyPatch) -> None:
    def manifest(family: str) -> dict[str, Dataset]:
        return {DATASET.name: DATASET}

    monkeypatch.setattr(data, "manifest", manifest)


@pytest.mark.usefixtures("declared")
def test_a_file_is_downloaded_once_and_checked_every_time(server: Server, folders: Folders) -> None:
    assert data.download(DATASET, folders.data) == ("part/a.csv",)
    assert data.download(DATASET, folders.data) == ()
    assert server.asked == [FILE.url]
    found = data.locate("any", DATASET.name, folders.data)
    assert (found / "part" / "a.csv").read_bytes() == CONTENT
    (found / "part" / "a.csv").write_bytes(CONTENT[::-1])
    with pytest.raises(DatasetMissing, match=r"part/a\.csv missing or changed; run 'edgeforge fetch any'"):
        data.locate("any", DATASET.name, folders.data)


@pytest.mark.parametrize("wrong", [{"sha256": "0" * 64}, {"size": 10}, {"size": len(CONTENT) + 1}])
def test_another_file_is_never_left_on_disk(server: Server, folders: Folders, wrong: dict[str, object]) -> None:
    with pytest.raises(DatasetMissing, match="not the file that was declared"):
        data.download(replace(DATASET, files=(replace(FILE, **wrong),)), folders.data)
    assert [path for path in folders.data.rglob("*") if path.is_file()] == []


def test_a_download_stops_when_it_is_longer_than_declared(folders: Folders, monkeypatch: pytest.MonkeyPatch) -> None:
    class Endless(io.RawIOBase):
        """It answers for ever, and it is also the server."""

        given = 0

        def open(self, url: str, timeout: float) -> "Endless":
            return self

        def read(self, size: int = -1) -> bytes:
            self.given += size
            return bytes(size)

    server = Endless()
    monkeypatch.setattr(data, "_opener", lambda: server)
    with pytest.raises(DatasetMissing, match="not the file"):
        data.download(DATASET, folders.data)
    assert server.given <= 2 * data.BLOCK


@pytest.mark.parametrize("url", ["http://example.org/a", "file:///etc/passwd", "ftp://example.org/a"])
def test_only_https_is_opened_also_after_a_redirection(url: str) -> None:
    with pytest.raises(ValueError, match="is not https"):
        replace(FILE, url=url)
    with pytest.raises(urllib.error.URLError, match="unknown url type"):
        data._opener().open(url)  # pyright: ignore[reportPrivateUsage]


def test_a_request_does_not_say_who_asks() -> None:
    assert data._opener().addheaders == [("User-Agent", "edgeforge")]  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize("path", ["../a.csv", "/etc/passwd", "a/../../b"])
def test_nothing_is_written_outside_the_folder(path: str) -> None:
    with pytest.raises(ValueError, match="leaves its folder"):
        replace(FILE, path=path)
    with pytest.raises(ValueError, match="leaves its folder"):
        replace(DATASET, name=path)


@pytest.mark.usefixtures("declared")
def test_a_sample_takes_the_place_of_the_data_and_says_so(server: Server, folders: Folders) -> None:
    data.write_sample(DATASET.name, {"part/a.csv": b"1,2\n"}, folders.data)
    assert data.declared("any", DATASET.name, folders.data).label.startswith("sample:")
    assert (data.locate("any", DATASET.name, folders.data) / "part" / "a.csv").read_bytes() == b"1,2\n"
    data.write_sample(DATASET.name, {"part/a.csv": b"3,4\n"}, folders.data)
    data.download(DATASET, folders.data)
    assert data.declared("any", DATASET.name, folders.data) == DATASET


def test_a_sample_never_replaces_real_data(folders: Folders) -> None:
    (folders.data / "toy").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="not a sample"):
        data.write_sample("toy", {"a.csv": b"1\n"}, folders.data)


def test_a_family_without_downloads_has_an_empty_manifest() -> None:
    assert data.manifest("synthetic") == {}


def test_the_label_depends_on_the_files_and_not_on_the_citation(tmp_path: Path) -> None:
    assert replace(DATASET, citation="Another").label == DATASET.label
    assert replace(DATASET, files=(replace(FILE, sha256="0" * 64),)).label != DATASET.label
