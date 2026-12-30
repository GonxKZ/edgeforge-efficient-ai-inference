"""INT8 with scales fixed during calibration, written in the dialect that the engine computes in integers.

Only products with weights are quantized. Turning Softmax and the products of the attention into
integers made PatchTST slower and less accurate, so they are left out and named in `skipped`.
"""

import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
import onnx
from onnx import numpy_helper

from edgeforge import provenance, serde
from edgeforge.contracts.arrays import TensorMap
from edgeforge.contracts.artifact import Artifact
from edgeforge.contracts.compression import Recipe, RecipeRequest
from edgeforge.contracts.family import CalibrationSet, FamilyInfo
from edgeforge.contracts.precision import Activations, DType, Granularity, Precision, QuantParams
from edgeforge.contracts.variant import CalibrationSpec
from edgeforge.export.onnx import write_expected
from edgeforge.ort import Native
from edgeforge.quantize.params import affine, load_params, save_params, symmetric, symmetric_range
from edgeforge.quantize.qdq import Dialect, HeavyNode, heavy, stored_name, write
from edgeforge.recipes.onnx_float.recipe import OnnxFloat
from edgeforge.store.files import record

TRAINED = "quantization.npz"  # QAT leaves its scales in the checkpoint with this name
WRITTEN = Precision(DType.INT8, DType.INT8, Activations.STATIC, Granularity("channel"))


@dataclass(frozen=True, slots=True)
class Options:
    dialect: Dialect = Dialect.INPUTS_AND_OUTPUTS
    activations: Literal["uint8", "int8"] = "uint8"


def ranges(path: Path, names: Iterable[str], batches: Iterable[TensorMap]) -> dict[str, tuple[float, float]]:
    """Smallest and largest value that each tensor takes over the calibration data."""
    model = onnx.load(path)
    given, wanted = {i.name for i in model.graph.input}, sorted(set(names))
    inside = [n for n in wanted if n not in given]
    model.graph.output.extend(onnx.helper.make_empty_tensor_value_info(n) for n in inside)
    session = Native(model.SerializeToString(), optimize=False)
    found = dict.fromkeys(wanted, (np.inf, -np.inf))
    for batch in batches:
        seen = session.run(batch, inside) | {k: v for k, v in batch.items() if k in wanted}
        for name, value in seen.items():
            real = np.asarray(value, np.float32)
            found[name] = (min(found[name][0], float(real.min())), max(found[name][1], float(real.max())))
    return found


def calibrate(
    source: Path, nodes: Iterable[HeavyNode], data: CalibrationSet, options: Options
) -> dict[str, QuantParams]:
    nodes = tuple(nodes)
    tensors = {t.name: numpy_helper.to_array(t) for t in onnx.load(source).graph.initializer}
    reach = ranges(source, [name for n in nodes for name in (n.inputs[0], n.output)], data.batches)
    scale = affine if options.activations == "uint8" else symmetric_range
    params: dict[str, QuantParams] = {}
    for node in nodes:
        params[f"{node.layer}.weight"] = symmetric(tensors[str(node.weight)], axis=node.axis)
        for key, tensor in (("input", node.inputs[0]), ("output", node.output)):
            params[f"{node.layer}.{key}"] = replace(scale(*reach[tensor]), calibration_sha256=data.sha256)
    return params


def left_out(nodes: Iterable[HeavyNode], exceptions: Mapping[str, Precision]) -> dict[str, str]:
    """Say which layers stay in floating point, and why."""
    named = {n.layer: n.weight is not None for n in nodes}
    skipped = {layer: "product of two activations" for layer, weighted in named.items() if not weighted}
    for layer, wanted in exceptions.items():
        if not named.get(layer):
            known = ", ".join(name for name, weighted in named.items() if weighted)
            raise ValueError(f"'{layer}' is not one of the layers with weights: {known}")
        if wanted != Precision():
            raise ValueError("this recipe can leave a layer in FP32, and in no other type")
        skipped[layer] = "exception of the variant"
    return skipped


class OnnxStatic:
    format = "onnx"

    def refuses(self, family: FamilyInfo, precision: Precision) -> str | None:
        return None if precision == WRITTEN else "this recipe only writes static INT8, with a scale for each channel"

    def build(self, request: RecipeRequest) -> Artifact:
        started, options = time.time(), serde.rebuild(Options, dict(request.parameters))
        wanted = request.calibration or CalibrationSpec()
        if wanted.criterion != "max":
            raise ValueError(f"this recipe takes the largest value it sees, not '{wanted.criterion}'")
        plain = request.base or OnnxFloat().build(_in_float(request))
        request.workdir.mkdir(parents=True, exist_ok=True)
        source, target = plain.root / "main.onnx", request.workdir / "main.onnx"
        nodes = heavy(source)
        skipped = left_out(nodes, request.exceptions)
        chosen = [n for n in nodes if n.layer not in skipped]
        data: dict[str, str] = {}
        if any(f.path == TRAINED for f in request.checkpoint.files):
            learned, names = load_params(request.checkpoint.root / TRAINED), {n.layer for n in chosen}
            params = {key: scale for key, scale in learned.items() if key.rpartition(".")[0] in names}
        else:
            calibration = request.family.calibration(wanted, batch_size=32)
            params, data = calibrate(source, chosen, calibration, options), {"calibration": calibration.sha256}
        done = write(source, target, dialect=options.dialect, params=params)
        skipped |= {n.layer: "the checkpoint brings no scale for it" for n in chosen if n.layer not in done}
        save_params(request.workdir / "quantization.npz", params)
        reference = write_expected(request.family, request.checkpoint, params, plain.root, request.workdir)
        files = ("main.onnx", reference, "quantization.npz")
        return replace(
            plain,
            variant=request.variant,
            root=request.workdir,
            model_files=("main.onnx",),
            files=tuple(record(request.workdir, f) for f in files),
            graphs={"main": plain.graphs["main"]},
            declared=request.precision,
            layers=tuple(replace(n, weight=stored_name(str(n.weight))) if n.name in done else n for n in plain.layers),
            quantized=done,
            skipped=skipped,
            provenance=provenance.stamp(started=started, parents=(request.checkpoint.sha256,), data=data),
        )


def _in_float(request: RecipeRequest) -> RecipeRequest:
    """Ask for the file this recipe starts from, when nobody has it yet."""
    folder = request.workdir / "float"
    return replace(request, precision=Precision(), calibration=None, exceptions={}, parameters={}, workdir=folder)


def create() -> Recipe:
    return OnnxStatic()
