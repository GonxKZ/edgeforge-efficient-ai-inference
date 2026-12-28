"""Quality tables on disk: light enough to be published next to the result they support."""

from pathlib import Path

import numpy as np

from edgeforge import serde
from edgeforge.contracts.quality import QualityTable, Split, SuiteSpec

COLUMNS = ("example", "value", "weight", "group", "cluster")


def save(table: QualityTable, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    answer = {} if table.answer is None else {"answer": table.answer}
    np.savez_compressed(
        path,
        allow_pickle=False,
        suite=serde.dumps(table.suite, indent=None).decode(),
        split=table.split.value,
        data_sha256=table.data_sha256,
        group_names=np.array(table.group_names, dtype=np.str_),
        **{name: getattr(table, name) for name in COLUMNS},
        **answer,
        **{f"extra.{k}": v for k, v in table.extra.items()},
    )


def load(path: Path) -> QualityTable:
    with np.load(path, allow_pickle=False) as stored:
        return QualityTable(
            suite=serde.loads(SuiteSpec, str(stored["suite"]).encode()),
            split=Split(str(stored["split"])),
            data_sha256=str(stored["data_sha256"]),
            group_names=tuple(str(n) for n in stored["group_names"]),
            answer=stored.get("answer"),
            extra={k.removeprefix("extra."): stored[k] for k in stored if k.startswith("extra.")},
            **{name: stored[name] for name in COLUMNS},
        )
