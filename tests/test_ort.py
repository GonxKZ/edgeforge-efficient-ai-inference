"""The thin layer over ONNX Runtime."""

import json
import shutil
import subprocess
import sys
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


INPUTS = {"Conv": [1, 64, 1, 1], "MatMul": [1, 64], "Gemm": [1, 64]}
LARGEST = 64 * 255 * 127  # what 64 products of the largest numbers of 8 bits add up to
ASK = f"""
import json, sys
from pathlib import Path
import numpy as np
from edgeforge import ort
if sys.argv[2:]:
    ort.VNNI = False
given = {{name: np.full(shape, 255, np.float32) for name, shape in {INPUTS}.items()}}
print(json.dumps({{name: value.max().item() for name, value in ort.Native(Path(sys.argv[1])).run(given).items()}}))
"""


def largest() -> bytes:
    """Ask for the largest sum in each kind of product, with the pairs that turn them into integer kernels."""
    values = {"one": np.float32(1), "step": np.float32(LARGEST / 255), "zero": np.uint8(0)}
    for op in INPUTS:
        values |= {f"{op}.w": np.full((1, 64, 1, 1) if op == "Conv" else (64, 1), 127, np.int8), f"{op}.z": np.int8(0)}
    nodes = [
        node
        for op in INPUTS
        for node in (
            helper.make_node("QuantizeLinear", [op, "one", "zero"], [f"{op}.a"]),
            helper.make_node("DequantizeLinear", [f"{op}.a", "one", "zero"], [f"{op}.b"]),
            helper.make_node("DequantizeLinear", [f"{op}.w", "one", f"{op}.z"], [f"{op}.c"]),
            helper.make_node(op, [f"{op}.b", f"{op}.c"], [f"{op}.d"]),
            helper.make_node("QuantizeLinear", [f"{op}.d", "step", "zero"], [f"{op}.e"]),
            helper.make_node("DequantizeLinear", [f"{op}.e", "step", "zero"], [f"{op}.sum"]),
        )
    ]
    given = [helper.make_tensor_value_info(op, TensorProto.FLOAT, shape) for op, shape in INPUTS.items()]
    sums = [helper.make_tensor_value_info(f"{op}.sum", TensorProto.FLOAT, None) for op in INPUTS]
    constants = [numpy_helper.from_array(np.asarray(value), name) for name, value in values.items()]
    graph = helper.make_graph(nodes, "largest", given, sums, constants)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=10).SerializeToString()


@pytest.mark.parametrize("imitated", [False, True], ids=["on this processor", "without VNNI"])
def test_integer_products_do_not_overflow(tmp_path: Path, imitated: bool) -> None:
    """Without VNNI, ONNX Runtime adds two products of 8 bits in 16, where the largest ones do not fit.

    Valgrind imitates a processor of those, and only /proc/cpuinfo still speaks of the real one.
    """
    if imitated and shutil.which("valgrind") is None:
        pytest.skip("Valgrind is not installed")
    path = tmp_path / "main.onnx"
    path.write_bytes(largest())
    order = [sys.executable, "-c", ASK, str(path)]
    if imitated:
        order = ["valgrind", "--tool=none", "--quiet", *order, "without VNNI"]
    done = subprocess.run(order, capture_output=True, text=True, check=True)
    assert json.loads(done.stdout) == {f"{op}.sum": LARGEST for op in INPUTS}
