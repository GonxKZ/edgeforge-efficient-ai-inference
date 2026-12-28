"""Write QuantizeLinear / DequantizeLinear pairs with scales that were already chosen.

The same scales need two dialects. ONNX Runtime only computes in integers when it also sees
the output and an int32 bias; TensorRT wants neither, and OpenVINO is more accurate without them.
"""

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from edgeforge.contracts.precision import QuantParams
from edgeforge.quantize.params import LayerParams, quantize

HEAVY = ("Conv", "MatMul", "Gemm")
ACTIVATION_FUNCTIONS = ("Relu", "Clip")
STORED = {"int8": np.int8, "uint8": np.uint8}
SCOPES = "pkg.torch.onnx.name_scopes"  # where the exporter notes the path of the module


class Dialect(StrEnum):
    INPUTS = "inputs"  # TensorRT, OpenVINO
    INPUTS_AND_OUTPUTS = "inputs_and_outputs"  # ONNX Runtime


@dataclass(frozen=True, slots=True)
class HeavyNode:
    layer: str  # path of the PyTorch module
    node: str  # name of the operator in the file
    op: str
    inputs: tuple[str, ...]  # activations that enter: two if it has no weights
    weight: str | None
    axis: int | None  # where the output channels are in the stored weight
    bias: str | None
    output: str  # after its activation function, if it is the only reader
    last: bool  # nothing heavy comes after: its output stays in floating point


def stored_name(tensor: str) -> str:
    """Name the integers that take the place of a weight in the file."""
    return f"{tensor}__q"


def _layer(node: onnx.NodeProto, weight: str | None) -> str:
    """The exporter renames the weight of a Linear, but it notes the path of the module in the node.

    One module can hold several products without weights, so those also carry the name of the node.
    """
    if weight is not None and weight.endswith(".weight"):
        return weight.removesuffix(".weight")
    scopes = next((m.value for m in node.metadata_props if m.key == SCOPES), None)
    module = node.name if scopes is None else str(ast.literal_eval(scopes)[-2])
    return module if weight is not None else f"{module}:{node.name}".removeprefix(":")


def _weight_axis(node: onnx.NodeProto, rank: int) -> int:
    transposed = any(a.name == "transB" and a.i for a in node.attribute)
    return 0 if node.op_type == "Conv" or transposed else rank - 1


def heavy(path: Path) -> tuple[HeavyNode, ...]:
    """Describe the operators that take the time, in the order in which they run."""
    graph = onnx.load(path).graph
    ranks = {i.name: len(i.dims) for i in graph.initializer}
    readers: dict[str, list[onnx.NodeProto]] = {}
    for node in graph.node:
        for name in node.input:
            readers.setdefault(name, []).append(node)
    results = {o.name for o in graph.output}

    def output(node: onnx.NodeProto) -> str:
        after = readers.get(node.output[0], [])
        alone = len(after) == 1 and after[0].op_type in ACTIVATION_FUNCTIONS and node.output[0] not in results
        return after[0].output[0] if alone else node.output[0]

    nodes = [n for n in graph.node if n.op_type in HEAVY]
    found: list[HeavyNode] = []
    for position, node in enumerate(nodes):
        weight = next((n for n in node.input[:2] if ranks.get(n, 0) > 1), None)
        found.append(
            HeavyNode(
                layer=_layer(node, weight),
                node=node.name,
                op=node.op_type,
                inputs=tuple(n for n in node.input[:2] if n not in ranks),
                weight=weight,
                axis=None if weight is None else _weight_axis(node, ranks[weight]),
                bias=node.input[2] if len(node.input) > 2 and node.input[2] in ranks else None,
                output=output(node),
                last=position == len(nodes) - 1,
            )
        )
    return tuple(found)


@dataclass(slots=True)
class _Plan:
    """New constants, and the nodes that give the quantized version of each tensor."""

    constants: list[onnx.TensorProto] = field(default_factory=list[onnx.TensorProto])
    ready: dict[str, list[onnx.NodeProto]] = field(default_factory=dict[str, list[onnx.NodeProto]])
    leaving: set[str] = field(default_factory=set[str])  # tensors whose readers all take the quantized version

    def _scale(self, name: str, params: QuantParams) -> list[str]:
        zero = params.zero_point.astype(STORED[params.stored])
        parts = [
            numpy_helper.from_array(params.scale, f"{name}__scale"),
            numpy_helper.from_array(zero, f"{name}__zero"),
        ]
        self.constants += parts
        return [p.name for p in parts]

    def activation(self, name: str, params: QuantParams) -> None:
        if name not in self.ready:
            scale = self._scale(name, params)
            stored = stored_name(name)
            down = helper.make_node("QuantizeLinear", [name, *scale], [stored], name=f"{name}__quantize")
            up = helper.make_node("DequantizeLinear", [stored, *scale], [f"{name}__dq"], name=f"{name}__read")
            self.ready[name] = [down, up]

    def weight(self, tensor: onnx.TensorProto, params: QuantParams) -> None:
        if tensor.name not in self.ready:
            levels = quantize(numpy_helper.to_array(tensor), params).astype(STORED[params.stored])
            self._constant(tensor.name, levels, self._scale(tensor.name, params), params.axis)

    def bias(self, tensor: onnx.TensorProto, scale: np.ndarray) -> None:
        """The integer product adds the bias as int32 in units of (input scale) x (weight scale)."""
        if tensor.name not in self.ready:
            levels = np.clip(np.rint(numpy_helper.to_array(tensor) / scale), -(2**31) + 1, 2**31 - 1).astype(np.int32)
            self.constants.append(numpy_helper.from_array(scale, f"{tensor.name}__scale"))
            self._constant(tensor.name, levels, [f"{tensor.name}__scale"], 0)

    def _constant(self, name: str, levels: np.ndarray, scale: list[str], axis: int | None) -> None:
        stored = stored_name(name)
        self.constants.append(numpy_helper.from_array(levels, stored))
        read = helper.make_node("DequantizeLinear", [stored, *scale], [f"{name}__dq"], name=f"{name}__read", axis=axis)
        self.ready[name] = [read]

    def rewire(self, nodes: list[onnx.NodeProto], chosen: set[str]) -> Iterator[onnx.NodeProto]:
        written: set[str] = set()
        for node in nodes:
            for position, name in enumerate(node.input):
                if name in self.ready and (node.name in chosen or name in self.leaving):
                    if name not in written:
                        yield from self.ready[name]
                        written.add(name)
                    node.input[position] = f"{name}__dq"
            yield node


def write(source: Path, target: Path, *, dialect: Dialect, params: LayerParams) -> tuple[str, ...]:
    """Quantize the layers that have parameters and return their names, in order."""
    model = onnx.load(source)
    graph = model.graph
    tensors: Mapping[str, onnx.TensorProto] = {i.name: i for i in graph.initializer}
    results = {o.name for o in graph.output}
    chosen = [n for n in heavy(source) if n.weight is not None and f"{n.layer}.weight" in params]
    plan = _Plan()
    for node in chosen:
        weight, entering = params[f"{node.layer}.weight"], params.get(f"{node.layer}.input")
        plan.weight(tensors[str(node.weight)], weight)
        if entering is None:
            continue
        plan.activation(node.inputs[0], entering)
        if dialect is Dialect.INPUTS:
            continue
        if node.bias is not None:
            plan.bias(tensors[node.bias], np.atleast_1d(entering.scale * weight.scale).astype(np.float32))
        leaving = params.get(f"{node.layer}.output")
        if leaving is not None and not node.last and node.output not in results:
            plan.activation(node.output, leaving)
            plan.leaving.add(node.output)
    ordered = list(plan.rewire(list(graph.node), {n.node for n in chosen}))
    for name in plan.ready:
        if name in tensors:
            graph.initializer.remove(tensors[name])
    graph.initializer.extend(plan.constants)
    del graph.node[:]
    graph.node.extend(ordered)
    onnx.checker.check_model(model)
    onnx.save(model, target)
    return tuple(n.layer for n in chosen)
