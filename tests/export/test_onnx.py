"""The exported file: right for any size, equal every time and with nothing about this computer."""

import getpass
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import onnx
import pytest
import torch
from torch import nn

from edgeforge.contracts.artifact import TensorSpec
from edgeforge.contracts.family import GraphSource, ModelFamily
from edgeforge.export import onnx as exporter
from edgeforge.ort import Native
from edgeforge.registry import family


class Mixer(nn.Module):
    """Two inputs with two free axes, one of them shared."""

    def __init__(self, wide: int = 3) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(2, 4, 3, padding=1, bias=False), nn.BatchNorm2d(4), nn.ReLU())
        self.body = nn.Conv2d(4, 4, 3, stride=2, padding=1, groups=2)
        self.head = nn.Linear(4, wide)

    def forward(self, image: torch.Tensor, words: torch.Tensor) -> torch.Tensor:
        seen = self.body(self.stem(image)).mean((2, 3))
        return self.head(seen[:, None] + words)


def mixer(*example: torch.Tensor, wide: int = 3) -> GraphSource:
    torch.manual_seed(0)
    return GraphSource(
        "main",
        Mixer(wide).eval(),
        example or (torch.randn(2, 2, 8, 8), torch.randn(2, 5, 4)),
        (TensorSpec("image", "float32", ("batch", 2, 8, 8)), TensorSpec("words", "float32", ("batch", "length", 4))),
        (TensorSpec("answer", "float32", ("batch", "length", wide)),),
    )


def given(batch: int, length: int) -> dict[str, np.ndarray]:
    draw = np.random.default_rng(batch)
    return {
        "image": draw.normal(0, 1, (batch, 2, 8, 8)).astype(np.float32),
        "words": draw.normal(0, 1, (batch, length, 4)).astype(np.float32),
    }


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, exporter.Exported, GraphSource]:
    folder, source = tmp_path_factory.mktemp("export"), mixer()
    return folder, exporter.export(source, folder), source


@pytest.mark.parametrize(("batch", "length"), [(1, 1), (1, 7), (3, 1), (3, 9), (2, 5)])
def test_the_file_answers_like_the_module_with_other_sizes(
    exported: tuple[Path, exporter.Exported, GraphSource], batch: int, length: int
) -> None:
    folder, done, source = exported
    inputs = given(batch, length)
    got = np.asarray(Native(folder / done.file).run(inputs)["answer"], np.float32)
    np.testing.assert_allclose(got, exporter.answers(source, inputs)["answer"], atol=1e-5)


def test_the_file_says_nothing_about_this_computer(exported: tuple[Path, exporter.Exported, GraphSource]) -> None:
    """The exporter notes the lines of code behind each operator, with their folders."""
    raw = (exported[0] / exported[1].file).read_bytes()
    for secret in (str(Path.home()), str(Path(exporter.__file__).parent), f"/{getpass.getuser()}/", "stack_trace"):
        assert secret.encode() not in raw


def test_the_same_model_gives_the_same_bytes(
    exported: tuple[Path, exporter.Exported, GraphSource], tmp_path: Path
) -> None:
    done = exporter.export(mixer(), tmp_path)
    assert (tmp_path / done.file).read_bytes() == (exported[0] / exported[1].file).read_bytes()


def test_the_layers_carry_their_size_and_their_products(
    exported: tuple[Path, exporter.Exported, GraphSource],
) -> None:
    layers = {layer.name: layer for layer in exported[1].layers}
    assert list(layers) == ["stem.0", "body", "head"]
    assert layers["stem.0"].macs == 8 * 8 * 4 * 2 * 9
    assert layers["body"].macs == 4 * 4 * 4 * 2 * 9  # each output channel only sees the half of its group
    assert layers["head"].macs == 5 * 4 * 3  # five words in the example
    assert layers["head"].nonzero == 12
    assert [layer.channel_axis for layer in layers.values()] == [0, 0, 1]


@pytest.mark.parametrize(
    ("example", "message"),
    [
        ((torch.zeros(1, 2, 8, 8), torch.zeros(1, 5, 4)), "larger than one"),
        ((torch.zeros(5, 2, 8, 8), torch.zeros(5, 5, 4)), "must be different"),
        ((torch.zeros(2, 2, 8, 8), torch.zeros(3, 5, 4)), "must be different"),
    ],
    ids=["one", "two that measure the same", "one with two sizes"],
)
def test_an_example_that_would_give_a_wrong_file_is_refused(
    tmp_path: Path, example: tuple[torch.Tensor, ...], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        exporter.export(mixer(*example), tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_the_same_tensor_in_two_inputs_is_refused(tmp_path: Path) -> None:
    source = next(s for s in family("synthetic_text").network().graphs(nn.Identity()) if s.name == "decode")
    words, key, _ = source.example
    with pytest.raises(ValueError, match="same tensor"):
        exporter.export(replace(source, example=(words, key, key)), tmp_path)


def test_a_network_that_does_not_answer_with_numbers_is_refused() -> None:
    """No engine could be compared with it. A training that diverged leaves one."""
    source = mixer()
    torch.nn.init.constant_(source.module.get_parameter("head.bias"), torch.nan)
    with pytest.raises(FloatingPointError, match="finite"):
        exporter.answers(source, given(2, 5))


def test_folding_the_normalization_does_not_change_the_answer() -> None:
    source = mixer()
    inputs = tuple(torch.from_numpy(part) for part in given(4, 5).values())
    with torch.inference_mode():
        before = source.module(*inputs)
        folded = exporter.fold_batch_norm(source.module)
        after = folded(*inputs)
    assert not any(isinstance(part, nn.BatchNorm2d) for part in folded.modules())
    np.testing.assert_allclose(after.numpy(), before.numpy(), atol=1e-6)


def test_a_weight_of_two_graphs_is_on_disk_once(tmp_path: Path) -> None:
    text = family("synthetic_text").network()
    sources = text.graphs(text.build("tiny-text").eval())
    files = [exporter.export(source, tmp_path).file for source in sources]
    whole = [(tmp_path / file).stat().st_size for file in files]
    inputs = family("synthetic_text").inputs(batch=2, length=None, seed=0)
    before = Native(tmp_path / files[0]).run(inputs)["logits"]
    assert exporter.share_weights(tmp_path, files) == ("main.onnx", "decode.onnx", "weights.bin")
    shared = [(tmp_path / file).stat().st_size for file in (*files, "weights.bin")]
    assert sum(shared) < 0.75 * sum(whole)
    np.testing.assert_array_equal(Native(tmp_path / files[0]).run(inputs)["logits"], before)
    places = [
        {(e.key, e.value) for e in tensor.external_data}
        for file in files
        for tensor in onnx.load(tmp_path / file, load_external_data=False).graph.initializer
        if tensor.external_data
    ]
    assert len(places) == 2 * len({tuple(sorted(place)) for place in places})
    assert all(int(dict(place)["offset"]) % exporter.PAGE == 0 for place in places)


def test_a_single_graph_keeps_its_weights_inside(tmp_path: Path) -> None:
    assert exporter.share_weights(tmp_path, ["main.onnx"]) == ("main.onnx",)
    assert list(tmp_path.iterdir()) == []


def test_a_wide_answer_is_kept_in_part(tmp_path: Path) -> None:
    """A language model gives 49,152 numbers for each word."""

    class Inputs:
        def inputs(self, *, graph: str = "main", batch: int, length: int | None, seed: int) -> dict[str, np.ndarray]:
            return given(batch, 5)

    source = mixer(wide=2000)
    exporter.write_reference(cast(ModelFamily, Inputs()), source, tmp_path)
    whole = exporter.answers(source, given(exporter.PROBE, 5))["answer"]
    with np.load(tmp_path / exporter.REFERENCE, allow_pickle=False) as kept:
        columns = kept["columns.answer"]
        assert len(set(columns.tolist())) == exporter.COLUMNS
        assert columns.max() > 1990
        np.testing.assert_array_equal(kept["output.answer"], whole[..., columns])
        np.testing.assert_array_equal(kept["top.answer"], whole.argmax(-1))
