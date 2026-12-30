"""Files that a family declares in its `datasets.toml`: downloaded once and checked by hash every time.

The repository publishes the manifest, never the data. Nothing is unpacked: archives are read in place.
A family can also write a tiny made-up sample in the same place, so that the tests read files with the
same code; the sample brings its own manifest and every result that comes from it says so.
"""

import hashlib
import urllib.request
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path

from edgeforge import serde
from edgeforge.contracts.artifact import inside

BLOCK = 1 << 20
SAMPLE = "sample.json"


class DatasetMissing(Exception):
    """A file is not there or is not the expected one. The message says which command brings it."""


@dataclass(frozen=True, slots=True)
class RemoteFile:
    path: str  # relative to the folder of the data set
    url: str
    size: int
    sha256: str

    def __post_init__(self) -> None:
        inside(self.path)
        if not self.url.startswith("https://"):
            raise ValueError(f"'{self.url}' is not https")


@dataclass(frozen=True, slots=True)
class Dataset:
    name: str  # folder inside EDGEFORGE_DATA
    license: str
    homepage: str
    citation: str
    files: tuple[RemoteFile, ...]

    def __post_init__(self) -> None:
        inside(self.name)

    @property
    def label(self) -> str:
        """Identify the raw data in the provenance of a result; made-up data says so."""
        digest = serde.fingerprint([[f.path, f.sha256] for f in self.files])
        return f"sample:{digest}" if self.license == SAMPLE else digest


@dataclass(frozen=True, slots=True)
class Manifest:
    datasets: tuple[Dataset, ...] = ()


def manifest(family: str) -> dict[str, Dataset]:
    """Read `families/<family>/datasets.toml`; a family without downloads has no such file."""
    source = files("edgeforge.families") / family / "datasets.toml"
    if not source.is_file():
        return {}
    with as_file(source) as path:
        return {d.name: d for d in serde.load_toml(Manifest, path).datasets}


def declared(family: str, name: str, data: Path) -> Dataset:
    """Return what the folder must hold: the real files or, if somebody wrote one there, the sample."""
    note = data / name / SAMPLE
    return serde.loads(Dataset, note.read_bytes()) if note.is_file() else manifest(family)[name]


def write_sample(name: str, contents: Mapping[str, bytes], data: Path) -> None:
    """Write made-up files where a data set goes. Real data is never overwritten."""
    folder = data / name
    if folder.exists() and not (folder / SAMPLE).is_file():
        raise FileExistsError(f"{folder} holds something that is not a sample")
    records: list[RemoteFile] = []
    for path, content in contents.items():
        records.append(RemoteFile(path, "https://sample.invalid", len(content), hashlib.sha256(content).hexdigest()))
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(content)
    (folder / SAMPLE).write_bytes(serde.dumps(Dataset(name, SAMPLE, "", "", tuple(records))))


def _wrong(dataset: Dataset, data: Path) -> Iterator[RemoteFile]:
    for file in dataset.files:
        path = data / dataset.name / file.path
        if not path.is_file() or path.stat().st_size != file.size:
            yield file
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != file.sha256:
                yield file


def locate(family: str, name: str, data: Path) -> Path:
    """Return the folder of a data set once every file has the declared hash."""
    dataset = declared(family, name, data)
    if lacks := [f.path for f in _wrong(dataset, data)]:
        raise DatasetMissing(f"{name}: {', '.join(lacks[:3])} missing or changed; run 'edgeforge fetch {family}'")
    return data / name


def _opener() -> urllib.request.OpenerDirector:
    """Only https, also after a redirection, and without anything that identifies the user."""
    opener = urllib.request.OpenerDirector()
    for handler in (
        urllib.request.HTTPSHandler,
        urllib.request.HTTPRedirectHandler,
        urllib.request.HTTPDefaultErrorHandler,
        urllib.request.HTTPErrorProcessor,
        urllib.request.UnknownHandler,
    ):
        opener.add_handler(handler())
    opener.addheaders = [("User-Agent", "edgeforge")]
    return opener


def download(dataset: Dataset, data: Path) -> tuple[str, ...]:
    """Bring what is missing and return its paths. A file with another size or hash is never left on disk."""
    opener, brought = _opener(), list[str]()
    for file in _wrong(dataset, data):
        target = data / dataset.name / file.path
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".partial")
        seen, size = hashlib.sha256(), 0
        try:
            with opener.open(file.url, timeout=60) as response, partial.open("wb") as out:
                while (block := response.read(BLOCK)) and size <= file.size:
                    size += len(block)
                    seen.update(block)
                    out.write(block)
            if (size, seen.hexdigest()) != (file.size, file.sha256):
                raise DatasetMissing(f"{file.url} is not the file that was declared")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
        brought.append(file.path)
    (data / dataset.name / SAMPLE).unlink(missing_ok=True)
    return tuple(brought)
