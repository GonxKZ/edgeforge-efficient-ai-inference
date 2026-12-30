"""Where things live. Three folders, each one from an environment variable; nothing else is configurable here."""

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Folders:
    data: Path  # downloaded data sets and weights, checked against the manifests of the families
    store: Path  # checkpoints and artifacts, in folders named after their hash
    results: Path  # light records that go into Git

    @staticmethod
    def from_environment() -> "Folders":
        home = Path(os.environ.get("EDGEFORGE_HOME", ".edgeforge"))
        return Folders(
            data=Path(os.environ.get("EDGEFORGE_DATA", home / "data")),
            store=Path(os.environ.get("EDGEFORGE_STORE", home / "store")),
            results=Path(os.environ.get("EDGEFORGE_RESULTS", "results")),
        )
