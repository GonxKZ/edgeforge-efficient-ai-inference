"""The thin layer over ONNX Runtime."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper
from onnx.external_data_helper import set_external_data

from edgeforge.ort import CPU, Native

WEIGHT = np.arange(1024, dtype=np.float32)


def adder(where: str | None = None) -> bytes:
    """Give `sum = x + weight` and `double = x + x`, with the weight in the file or in another one."""
    weight = numpy_helper.from_array(WEIGHT, "weight")
    if where is not None:
        set_external_data(weight, where, 0, WEIGHT.nbytes)
        weight.ClearField("raw_data")
    nodes = [helper.make_node("Add", ["x", "weight"], ["sum"]), helper.make_node("Add", ["x", "x"], ["double"])]
    given, sums, doubles = (helper.make_tensor_value_info(n, TensorProto.FLOAT, [1024]) for n in ("x", "sum", "double"))
    graph = helper.make_graph(nodes, "adder", [given], [sums, doubles], [weight])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=10).SerializeToString()


def test_it_runs_and_gives_only_what_is_asked() -> None:
    session, x = Native(adder()), np.ones(1024, np.float32)
    assert session.providers == (CPU,)
    assert session.outputs == ("sum", "double")
    assert list(session.run({"x": x}, ["double"])) == ["double"]
    np.testing.assert_array_equal(session.run({"x": x})["sum"], WEIGHT + 1)


def above(folder: Path) -> str:
    (folder.parent / "secret.bin").write_bytes(WEIGHT.tobytes())
    return "../secret.bin"


def absolute(folder: Path) -> str:
    return str(folder / above(folder))


def link(folder: Path) -> str:
    (folder / "weights.bin").symlink_to((folder / above(folder)).resolve())
    return "weights.bin"


@pytest.mark.parametrize("escape", [above, absolute, link])
def test_a_model_cannot_read_weights_outside_its_folder(tmp_path: Path, escape: Callable[[Path], str]) -> None:
    """A model that somebody else made could point to any file of this computer and give it back in its answers."""
    folder = tmp_path / "model"
    folder.mkdir()
    path = folder / "main.onnx"
    (folder / "beside.bin").write_bytes(WEIGHT.tobytes())
    path.write_bytes(adder("beside.bin"))
    np.testing.assert_array_equal(Native(path).run({"x": np.zeros(1024, np.float32)})["sum"], WEIGHT)
    path.write_bytes(adder(escape(folder)))
    with pytest.raises(Exception, match="External data path validation failed"):
        Native(path)
    with pytest.raises(onnx.checker.ValidationError):
        onnx.checker.check_model(str(path))
