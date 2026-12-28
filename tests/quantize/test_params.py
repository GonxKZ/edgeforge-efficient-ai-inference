"""Scales: the same integers as ONNX, and never further than half a step."""

from pathlib import Path

import numpy as np
import onnx
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.extra import numpy as arrays
from onnx import helper

from edgeforge.contracts.precision import QuantParams
from edgeforge.ort import Native
from edgeforge.quantize.params import affine, dequantize, load_params, quantize, save_params, symmetric, symmetric_range

VALUES = arrays.arrays(np.float32, (3, 5), elements=st.floats(-1e4, 1e4, width=32))


@given(VALUES)
def test_a_value_moves_half_a_step_at_most(values: np.ndarray) -> None:
    whole = [symmetric(values), symmetric(values, bits=4), affine(float(values.min()), float(values.max()))]
    for params in (*whole, symmetric(values, axis=0)):
        step = params.scale if params.axis is None else params.scale[:, None]
        error = np.abs(dequantize(quantize(values, params), params) - values)
        assert (error <= 0.5 * step * (1 + 1e-4)).all()


@given(st.floats(-1e3, 1e3), st.floats(-1e3, 1e3))
@example(0.0, 5e-324)  # its step does not exist in FP32
@example(-1e-40, 0.0)
def test_zero_stays_zero(one: float, other: float) -> None:
    """Padding is made of zeros, and a range can be null."""
    for params in (affine(min(one, other), max(one, other)), symmetric_range(min(one, other), max(one, other))):
        assert params.scale > 0
        assert dequantize(quantize(np.zeros(1), params), params) == 0


def test_each_channel_has_its_own_scale() -> None:
    values = np.array([[1.0, -2.0], [0.0, 0.0], [100.0, 50.0]])
    params = symmetric(values, axis=0)
    assert params.scale.tolist() == pytest.approx([2 / 127, 1.0, 100 / 127])
    assert quantize(values, params).tolist() == [[64, -127], [0, 0], [127, 64]]


@pytest.mark.parametrize("params", [affine(-1.0, 3.0), symmetric_range(-2.0, 1.0)], ids=["uint8", "int8"])
def test_the_integers_are_the_ones_of_onnx(params: QuantParams) -> None:
    """Also for the halves, that go to the even number, and outside the range."""
    halves = (np.arange(-300, 300) + 0.5) * params.scale
    values = np.concatenate([halves, np.linspace(-4, 4, 999)]).astype(np.float32)
    stored = np.dtype(params.stored)
    kind = helper.np_dtype_to_tensor_dtype(stored)
    graph = helper.make_graph(
        [helper.make_node("QuantizeLinear", ["x", "scale", "zero"], ["y"])],
        "quantize",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [None])],
        [helper.make_tensor_value_info("y", kind, [None])],
        [
            onnx.numpy_helper.from_array(params.scale, "scale"),
            onnx.numpy_helper.from_array(params.zero_point.astype(stored), "zero"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=10)
    answer = Native(model.SerializeToString()).run({"x": values})["y"].astype(np.int32)
    assert np.array_equal(quantize(values, params), np.maximum(answer, params.qmin))  # we do not use -128


def test_scales_come_back_from_disk(tmp_path: Path) -> None:
    given = {"head.weight": symmetric(np.eye(3), axis=1), "head.input": affine(-1, 2)}
    save_params(tmp_path / "scales.npz", given)
    found = load_params(tmp_path / "scales.npz")
    assert list(found) == list(given)
    for name, params in given.items():
        assert np.array_equal(found[name].scale, params.scale)
        assert np.array_equal(found[name].zero_point, params.zero_point)
        assert (found[name].stored, found[name].axis, found[name].qmax) == (params.stored, params.axis, params.qmax)


def test_scales_with_python_objects_are_refused(tmp_path: Path) -> None:
    """Reading them would run code."""
    rest = np.array([{"stored": "int8"}], dtype=object)
    parts = {"head.weight|scale": np.ones(1), "head.weight|zero_point": np.zeros(1), "head.weight|rest": rest}
    np.savez(tmp_path / "scales.npz", allow_pickle=True, **parts)
    with pytest.raises(ValueError, match="Object arrays cannot be loaded"):
        load_params(tmp_path / "scales.npz")
