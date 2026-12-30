"""Records go to disk and come back equal."""

from pathlib import Path

import pytest

from edgeforge import results
from edgeforge.contracts.quality import Interval
from edgeforge.serde import Unreadable


def test_records_come_back_equal(tmp_path: Path) -> None:
    kept = [Interval(0.1, 0.0, 0.2), Interval(1.0, -1.0, 3.0, 0.9)]
    path = results.save(tmp_path / "new" / "folder", "loss", kept)
    assert path == tmp_path / "new" / "folder" / "loss.json"
    assert results.load(path.parent, "loss", Interval) == tuple(kept)


def test_no_record_is_an_empty_answer(tmp_path: Path) -> None:
    assert results.load(tmp_path, "loss", Interval) == ()


@pytest.mark.parametrize("content", [b"", b'[{"value": 0.1, "low', b"\xff", b'[{"value": 0.1}]'])
def test_a_record_that_cannot_be_read_says_which_one_it_is(tmp_path: Path, content: bytes) -> None:
    (tmp_path / "loss.json").write_bytes(content)
    with pytest.raises(Unreadable, match=r"loss\.json: "):
        results.load(tmp_path, "loss", Interval)
