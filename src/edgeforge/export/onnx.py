"""Export once in floating point and describe what the file holds. Every other ONNX recipe starts from here."""

import hashlib
import logging
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import onnx
import torch
from numpy.typing import NDArray
from onnx import numpy_helper
from onnx.external_data_helper import set_external_data
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval

from edgeforge.contracts.arrays import TensorMap
from edgeforge.contracts.artifact import Checkpoint, GraphInfo, LayerInfo, LayerKind
from edgeforge.contracts.family import GraphSource, ModelFamily
from edgeforge.quantize.params import LayerParams
from edgeforge.quantize.qdq import SCOPES, heavy
from edgeforge.quantize.simulate import simulate
from edgeforge.store.weights import restore

OPSET = 20  # the newest one that all the engines read; INT4 in Q/DQ needs 21
PROBE = 16  # examples stored in reference.npz
COLUMNS = 512  # of each answer: a language model gives 49,152 numbers per word, and these are enough to compare
REFERENCE = "reference.npz"
WEIGHTS = "weights.bin"
PAGE = 4096  # so that an engine can map the file instead of reading it

# It warns four times in every export that torchvision is not installed, and nothing here uses it.
logging.getLogger("torch.onnx._internal.exporter._registration").setLevel(logging.ERROR)


@dataclass(frozen=True, slots=True)
class Exported:
    file: str
    graph: GraphInfo
    layers: tuple[LayerInfo, ...]


def fold_batch_norm(module: nn.Module) -> nn.Module:
    """Merge each Conv + BatchNorm pair of a Sequential into the convolution. The output does not change."""
    for child in module.children():
        fold_batch_norm(child)
    if isinstance(module, nn.Sequential):
        for i in range(len(module) - 1):
            first, second = module[i], module[i + 1]
            if isinstance(first, nn.Conv2d) and isinstance(second, nn.BatchNorm2d):
                module[i], module[i + 1] = fuse_conv_bn_eval(first, second), nn.Identity()
    return module


def prepared(family: ModelFamily, checkpoint: Checkpoint) -> nn.Module:
    """The module as it is exported and simulated: with the batch normalization already inside the convolutions."""
    return fold_batch_norm(restore(family, checkpoint))


def _multiplications(module: nn.Module, example: tuple[torch.Tensor, ...]) -> dict[str, int]:
    """Count the products that each layer makes for one example, from the shape of what it returns."""
    found: dict[str, int] = {}

    def watch(name: str, layer: nn.Conv2d | nn.Linear) -> torch.utils.hooks.RemovableHandle:
        def hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            channels = layer.out_channels if isinstance(layer, nn.Conv2d) else layer.out_features
            found[name] = output[0].numel() // channels * layer.weight.numel()

        return layer.register_forward_hook(hook)

    named = cast(Iterator[tuple[str, nn.Module]], module.named_modules())
    handles = [watch(name, layer) for name, layer in named if isinstance(layer, (nn.Conv2d, nn.Linear))]
    with torch.inference_mode():
        module(*example)
    for handle in handles:
        handle.remove()
    return found


def describe(path: Path, module: nn.Module, example: tuple[torch.Tensor, ...]) -> tuple[LayerInfo, ...]:
    tensors = {t.name: numpy_helper.to_array(t) for t in onnx.load(path).graph.initializer}
    macs = _multiplications(module, example)
    kinds = {"Conv": LayerKind.CONV, "Gemm": LayerKind.LINEAR, "MatMul": LayerKind.LINEAR}
    layers: list[LayerInfo] = []
    for node in heavy(path):
        weight = None if node.weight is None else tensors[node.weight]
        layers.append(
            LayerInfo(
                name=node.layer,
                kind=LayerKind.MATMUL if weight is None else kinds[node.op],
                weight=node.weight,
                activation=node.inputs[0] if node.inputs else None,
                output=node.output,
                weight_shape=() if weight is None else weight.shape,
                channel_axis=node.axis,
                macs=macs.get(node.layer, 0),
                nonzero=0 if weight is None else int(np.count_nonzero(weight)),
            )
        )
    return tuple(layers)


def _check_example(source: GraphSource) -> None:
    """The exporter fixes a free axis that is 1 in the example, ties two that measure the same, and joins
    two inputs that are the same tensor. It says nothing in the three cases, and the file answers wrong.
    """
    pairs = zip(source.inputs, source.example, strict=True)
    free = {(n, size) for t, x in pairs for n, size in zip(t.shape, x.shape, strict=True) if isinstance(n, str)}
    names, sizes = {name for name, _ in free}, {size for _, size in free}
    if 1 in sizes or not len(names) == len(sizes) == len(free):
        raise ValueError(f"the free axes of the example must be different and larger than one: {sorted(free)}")
    if len({id(x) for x in source.example}) < len(source.example):
        raise ValueError("the example gives the same tensor to two inputs")


def _clean(model: onnx.ModelProto) -> None:
    """Leave only the name of the module in each operator.

    The exporter also notes the lines of code behind it, with the folders of this computer. The file is
    published, and the same model must have the same hash anywhere.
    """
    graph = model.graph
    for node in graph.node:
        kept = [note for note in node.metadata_props if note.key == SCOPES]
        del node.metadata_props[:]
        node.metadata_props.extend(kept)
    for part in (graph, *graph.input, *graph.output, *graph.value_info, *graph.initializer):
        del part.metadata_props[:]


def export(source: GraphSource, folder: Path) -> Exported:
    _check_example(source)
    path = folder / f"{source.name}.onnx"
    dynamic = tuple(
        {i: torch.export.Dim.AUTO for i, size in enumerate(t.shape) if isinstance(size, str)} for t in source.inputs
    )
    torch.onnx.export(
        source.module.eval(),
        source.example,
        path,
        dynamo=True,
        opset_version=OPSET,
        external_data=False,
        dynamic_shapes=dynamic,
        input_names=[t.name for t in source.inputs],
        output_names=[t.name for t in source.outputs],
        verbose=False,
    )
    model = onnx.load(path)
    _clean(model)
    onnx.checker.check_model(model)
    onnx.save(model, path)
    domains = tuple(sorted({n.domain for n in model.graph.node} - {"", "ai.onnx"}))
    graph = GraphInfo(path.name, source.inputs, source.outputs, source.carry, domains)
    return Exported(path.name, graph, describe(path, source.module, source.example))


def share_weights(folder: Path, graphs: Sequence[str]) -> tuple[str, ...]:
    """Leave each weight once on disk when a model has several graphs, and return the files of the model."""
    if len(graphs) < 2:
        return tuple(graphs)
    places: dict[str, int] = {}
    with (folder / WEIGHTS).open("wb") as out:
        for file in graphs:
            model = onnx.load(folder / file)
            for tensor in model.graph.initializer:
                raw = tensor.raw_data
                if len(raw) < PAGE:
                    continue
                digest = hashlib.sha256(raw).hexdigest()
                if digest not in places:
                    out.write(bytes(-out.tell() % PAGE))
                    places[digest] = out.tell()
                    out.write(raw)
                set_external_data(tensor, WEIGHTS, places[digest], len(raw))
                tensor.ClearField("raw_data")
            (folder / file).write_bytes(model.SerializeToString())
    return (*graphs, WEIGHTS)


def answers(source: GraphSource, inputs: TensorMap, *, device: str = "cpu") -> dict[str, NDArray[np.float32]]:
    """Run the module of a graph from NumPy to NumPy. Its answers say who is right, so they must be numbers."""
    module = source.module.to(device)
    with torch.inference_mode():
        answer = module(*(torch.as_tensor(inputs[t.name]).to(device) for t in source.inputs))
    outputs = cast(tuple[torch.Tensor, ...], answer if isinstance(answer, tuple) else (answer,))
    found = {t.name: o.float().cpu().numpy() for t, o in zip(source.outputs, outputs, strict=True)}
    if not all(np.isfinite(value).all() for value in found.values()):
        raise FloatingPointError("the network does not answer with finite numbers: nothing can be compared with it")
    return found


def _spread(wide: int) -> NDArray[np.int64]:
    """Choose which numbers of an answer are kept: all of them or, if there are many, some at regular steps."""
    kept = min(wide, COLUMNS)
    return np.arange(kept, dtype=np.int64) * wide // kept


def write_reference(family: ModelFamily, source: GraphSource, folder: Path) -> str:
    """Store what this checkpoint answers in floating point, for the fidelity check of every engine."""
    inputs = family.inputs(batch=PROBE, length=None, seed=0)
    arrays = {f"input.{t.name}": np.asarray(inputs[t.name]) for t in source.inputs}
    for name, full in answers(source, inputs).items():
        columns = _spread(full.shape[-1])
        arrays |= {f"output.{name}": full[..., columns], f"columns.{name}": columns, f"top.{name}": full.argmax(-1)}
    np.savez(folder / REFERENCE, allow_pickle=False, **arrays)
    return REFERENCE


def write_expected(family: ModelFamily, checkpoint: Checkpoint, params: LayerParams, plain: Path, folder: Path) -> str:
    """Copy the reference of the floating-point file and add what the quantized one has to answer."""
    source = family.network().graphs(simulate(prepared(family, checkpoint), params))[0]
    with np.load(plain / REFERENCE, allow_pickle=False) as stored:
        arrays: dict[str, np.ndarray] = {name: stored[name] for name in stored}
    inputs = {t.name: arrays[f"input.{t.name}"] for t in source.inputs}
    for name, full in answers(source, inputs).items():
        arrays[f"expected.{name}"] = full[..., arrays[f"columns.{name}"]]
    np.savez(folder / REFERENCE, allow_pickle=False, **arrays)
    return REFERENCE
