"""Compare what an engine answers with the two answers stored in the artifact.

The stored examples go through in groups of the batch size of the cell, repeated if they are too
few. OpenVINO 2026.5 gave one file right answers for the first example of a batch and wrong ones
for the rest.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from edgeforge.contracts.arrays import Predictor, Tensor
from edgeforge.contracts.artifact import Artifact, TensorSpec
from edgeforge.contracts.engine import EXACT, Fidelity
from edgeforge.contracts.worker import OpenCell

FARTHEST = float(np.finfo(np.float32).max)


@dataclass(frozen=True, slots=True)
class Arguments:
    pass


def _cut(array: Tensor, spec: TensorSpec, length: int | None) -> Tensor:
    """Keep the first `length` positions: a causal model answers the same for a prefix."""
    if length is None or "length" not in spec.shape:
        return array
    return np.take(array, np.arange(length), axis=spec.shape.index("length"))


def _decibels(right: NDArray[np.float64], got: NDArray[np.float64]) -> float:
    noise = float(((right - got) ** 2).sum())
    return EXACT if noise == 0 else 10 * float(np.log10((right**2).sum() / noise))


def compare(artifact: Artifact, predict: Predictor, *, batch: int, length: int | None = None) -> Fidelity:
    graph = artifact.graphs["main"]
    output = graph.outputs[0]
    with np.load(artifact.root / "reference.npz", allow_pickle=False) as stored:
        inputs = {t.name: _cut(stored[f"input.{t.name}"], t, length) for t in graph.inputs}
        kept = {k: _cut(stored[f"{k}.{output.name}"], output, length) for k in ("output", "top")}
        if f"expected.{output.name}" in stored:
            kept["expected"] = _cut(stored[f"expected.{output.name}"], output, length)
        columns = stored[f"columns.{output.name}"]
    groups = np.resize(np.arange(len(kept["top"])), (-(-len(kept["top"]) // batch), batch))
    answer = np.concatenate([predict({k: v[g] for k, v in inputs.items()})[output.name] for g in groups])
    # An answer that is not finite, as those of half precision when it overflows, is as far as one can be.
    got = np.nan_to_num(answer[..., columns].astype(np.float64), nan=FARTHEST, posinf=FARTHEST, neginf=-FARTHEST)
    order = groups.reshape(-1)
    right = kept["output"][order].astype(np.float64)
    return Fidelity(
        sqnr_db=_decibels(right, got),
        max_abs=float(np.abs(right - got).max()),
        agreement=float((kept["top"][order] == answer.argmax(-1)).mean()),
        expected_db=_decibels(kept["expected"][order].astype(np.float64), got) if "expected" in kept else None,
    )


def run(cell: OpenCell, arguments: Arguments) -> Fidelity:
    predict = cell.family.whole(cell.spec.graph, cell.session)
    return compare(cell.artifact, predict, batch=cell.spec.batch, length=cell.spec.length)
