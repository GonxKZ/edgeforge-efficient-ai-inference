"""A checkpoint gives back the same network."""

from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from edgeforge.contracts.artifact import Checkpoint, Step
from edgeforge.registry import family
from edgeforge.store import weights


class Tied(nn.Module):
    """A word table that the last layer reads again."""

    def __init__(self) -> None:
        super().__init__()
        self.table, self.head = nn.Embedding(50, 8), nn.Linear(8, 50, bias=False)
        self.head.weight = self.table.weight


def test_the_restored_network_answers_the_same(untrained: Checkpoint) -> None:
    synthetic = family("synthetic")
    image = torch.randn(4, 1, 16, 16)
    module = synthetic.network().build("tiny", seed=3).eval()
    restored = weights.restore(synthetic, untrained)
    assert not restored.training
    assert torch.equal(restored(image), module(image))


def test_the_steps_of_a_checkpoint_give_its_shape_back(untrained: Checkpoint) -> None:
    pruned = replace(untrained, transforms=(Step("magnitude", {"zeros": 0.5}),))
    assert [n for n, _ in weights.rebuild(family("synthetic"), pruned).named_parameters()] == [
        n for n, _ in family("synthetic").network().build("tiny").named_parameters()
    ]


def test_a_shared_weight_is_written_once(tmp_path: Path) -> None:
    saved = weights.save(Tied(), "synthetic", "tiny", tmp_path / "tied")
    assert 50 * 8 * 4 < saved.files[0].size < 2 * 50 * 8 * 4
