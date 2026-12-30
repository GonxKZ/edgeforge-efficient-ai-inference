"""A block size and the granularity that uses it always go together."""

import pytest

from edgeforge.contracts.precision import Granularity


def test_a_block_size_goes_with_blocks_only() -> None:
    assert Granularity("block", 32).block == 32
    with pytest.raises(ValueError, match="block size"):
        Granularity("block")
    with pytest.raises(ValueError, match="block size"):
        Granularity("channel", 32)
