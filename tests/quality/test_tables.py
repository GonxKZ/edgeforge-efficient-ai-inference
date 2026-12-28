"""Answers on disk."""

from collections.abc import Callable
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest

from edgeforge.contracts.quality import QualityTable
from edgeforge.quality import tables

type Answers = Callable[..., QualityTable]


@pytest.mark.parametrize("change", [{}, {"answer": None}, {"extra": {"kl": np.array([0.5, 0.25])}}], ids=str)
def test_a_table_comes_back_equal(table: Answers, tmp_path: Path, change: dict[str, object]) -> None:
    given = replace(table([True, False]), **change)
    tables.save(given, tmp_path / "new" / "table.npz")
    found = tables.load(tmp_path / "new" / "table.npz")
    for name in (field.name for field in fields(QualityTable) if field.name != "extra"):
        assert np.array_equal(getattr(found, name), getattr(given, name)), name
        assert type(getattr(found, name)) is type(getattr(given, name)), name
    assert {name: column.tolist() for name, column in found.extra.items()} == {
        name: column.tolist() for name, column in given.extra.items()
    }


def test_a_table_with_python_objects_is_refused(table: Answers, tmp_path: Path) -> None:
    """Reading them would run code."""
    tables.save(table([True, False]), tmp_path / "table.npz")
    with np.load(tmp_path / "table.npz", allow_pickle=False) as stored:
        parts = {name: stored[name] for name in stored}
    parts["value"] = np.array([{"a": 1}, None], dtype=object)
    np.savez(tmp_path / "table.npz", allow_pickle=True, **parts)
    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        tables.load(tmp_path / "table.npz")
