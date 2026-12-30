"""The writer: where each dialect puts its pairs, and what it leaves alone."""

from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import numpy_helper
from torch import nn

from edgeforge.contracts.artifact import TensorSpec
from edgeforge.contracts.family import GraphSource
from edgeforge.contracts.precision import QuantParams
from edgeforge.export.onnx import export
from edgeforge.ort import Native
from edgeforge.quantize.params import affine, symmetric
from edgeforge.quantize.qdq import Dialect, heavy, stored_name, write


class Small(nn.Module):
    """A convolution with its activation function, a product without weights and two linear layers."""

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Conv2d(1, 4, 3, padding=1)
        self.middle, self.head = nn.Linear(4, 4), nn.Linear(4, 2)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.stem(image)).flatten(2).transpose(1, 2)
        return self.head(self.middle(x @ x.transpose(1, 2) @ x))


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> Path:
    torch.manual_seed(0)
    image, answer = (
        TensorSpec("image", "float32", ("batch", 1, 4, 4)),
        TensorSpec("answer", "float32", ("batch", 16, 2)),
    )
    folder = tmp_path_factory.mktemp("qdq")
    export(GraphSource("main", Small(), (torch.zeros(2, 1, 4, 4),), (image,), (answer,)), folder)
    return folder / "main.onnx"


def scales(path: Path, *layers: str) -> dict[str, QuantParams]:
    tensors = {t.name: numpy_helper.to_array(t) for t in onnx.load(path).graph.initializer}
    given: dict[str, QuantParams] = {}
    for node in heavy(path):
        if node.weight is not None and node.layer in layers:
            given[f"{node.layer}.weight"] = symmetric(tensors[node.weight], axis=node.axis)
            given |= {f"{node.layer}.input": affine(-4, 4), f"{node.layer}.output": affine(-4, 4)}
    return given


def quantized_tensors(path: Path) -> list[str]:
    return [n.input[0] for n in onnx.load(path).graph.node if n.op_type == "QuantizeLinear"]


def test_the_layers_are_called_like_their_modules(plain: Path) -> None:
    nodes = heavy(plain)
    assert [n.layer for n in nodes if n.weight] == ["stem", "middle", "head"]
    loose = [n for n in nodes if not n.weight]
    assert len(loose) == 2
    assert all(len(n.inputs) == 2 and n.layer == n.node for n in loose)
    assert [n.last for n in nodes] == [False] * 4 + [True]


def test_the_output_of_a_layer_is_taken_after_its_activation_function(plain: Path) -> None:
    after = {n.output[0]: n.op_type for n in onnx.load(plain).graph.node}
    assert after[heavy(plain)[0].output] == "Relu"


def test_one_dialect_quantizes_what_enters(plain: Path, tmp_path: Path) -> None:
    done = write(plain, tmp_path / "q.onnx", dialect=Dialect.INPUTS, params=scales(plain, "stem", "middle", "head"))
    assert done == ("stem", "middle", "head")
    entering = [n.inputs[0] for n in heavy(plain) if n.weight]
    assert quantized_tensors(tmp_path / "q.onnx") == entering
    stored = {t.name: t.data_type for t in onnx.load(tmp_path / "q.onnx").graph.initializer}
    assert onnx.TensorProto.INT32 not in stored.values()  # the bias stays in floating point


def test_the_other_one_also_quantizes_what_leaves_and_the_bias(plain: Path, tmp_path: Path) -> None:
    given = scales(plain, "stem", "middle", "head")
    write(plain, tmp_path / "q.onnx", dialect=Dialect.INPUTS_AND_OUTPUTS, params=given)
    stem, middle, head = (n for n in heavy(plain) if n.weight)
    pairs = quantized_tensors(tmp_path / "q.onnx")
    assert set(pairs) == {stem.inputs[0], stem.output, middle.inputs[0], middle.output, head.inputs[0]}
    assert head.output not in pairs  # nothing heavy comes after
    stored = {t.name: numpy_helper.to_array(t) for t in onnx.load(tmp_path / "q.onnx").graph.initializer}
    before = {t.name: numpy_helper.to_array(t) for t in onnx.load(plain).graph.initializer}
    bias = stored[stored_name(str(stem.bias))]
    scale = given["stem.input"].scale * given["stem.weight"].scale
    assert bias.dtype == np.int32
    np.testing.assert_allclose(bias * scale, before[str(stem.bias)], atol=float(scale.max()))


@pytest.mark.parametrize("dialect", Dialect)
def test_a_layer_without_scales_stays_as_it_was(plain: Path, tmp_path: Path, dialect: Dialect) -> None:
    assert write(plain, tmp_path / "q.onnx", dialect=dialect, params=scales(plain, "stem", "head")) == ("stem", "head")
    before, after = (
        {t.name: numpy_helper.to_array(t) for t in onnx.load(path).graph.initializer}
        for path in (plain, tmp_path / "q.onnx")
    )
    middle = next(n for n in heavy(plain) if n.layer == "middle")
    assert np.array_equal(after[str(middle.weight)], before[str(middle.weight)])
    gone = [str(n.weight) for n in heavy(plain) if n.layer in ("stem", "head")]
    assert not set(gone) & set(after)
    assert {after[stored_name(name)].dtype for name in gone} == {np.dtype(np.int8)}


def test_without_scales_nothing_changes(plain: Path, tmp_path: Path) -> None:
    assert write(plain, tmp_path / "q.onnx", dialect=Dialect.INPUTS, params={}) == ()
    image = {"image": np.random.default_rng(0).normal(0, 1, (3, 1, 4, 4)).astype(np.float32)}
    one, other = (Native(path).run(image)["answer"] for path in (plain, tmp_path / "q.onnx"))
    assert np.array_equal(one, other)
