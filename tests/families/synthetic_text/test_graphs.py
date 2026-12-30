"""One model with two graphs: the whole text at once, and word by word with the attention cache."""

from pathlib import Path

import numpy as np

from edgeforge import registry
from edgeforge.contracts.arrays import Json
from edgeforge.contracts.artifact import Step
from edgeforge.contracts.compression import RecipeRequest
from edgeforge.contracts.engine import CellSpec, Fidelity
from edgeforge.contracts.precision import Precision
from edgeforge.contracts.variant import EngineSpec
from edgeforge.quality.tables import load
from edgeforge.store import weights
from edgeforge.store.files import keep
from edgeforge.worker.client import WorkerClient
from edgeforge.worker.operations.evaluate import Written


def test_both_graphs_answer_the_same_in_the_worker(tmp_path: Path) -> None:
    family, store = registry.family("synthetic_text"), tmp_path / "store"
    module = family.network().build("tiny-text", seed=0)
    checkpoint = weights.save(module, "synthetic_text", "tiny-text", tmp_path / "weights")
    asked = RecipeRequest("fp32", family, checkpoint, Precision(), None, {}, {}, tmp_path / "work")
    built = keep(registry.recipe("onnx_float").build(asked), store)
    assert built.model_files == ("main.onnx", "decode.onnx", "weights.bin")  # the weights only once

    losses: list[np.ndarray] = []
    for graph in ("main", "decode"):
        cell = CellSpec("fp32", "synthetic_text", built.sha256, EngineSpec(Step("onnxruntime")), graph=graph, batch=4)
        target = tmp_path / f"{graph}.npz"
        wanted: dict[str, Json] = {"suite": "next-word", "split": "validation", "target": str(target), "limit": 32}
        with WorkerClient(cell, store=store) as worker:
            assert worker.call("fidelity", {}, Fidelity).sqnr_db > 100
            worker.call("evaluate", wanted, Written)
        losses.append(load(target).value)
    np.testing.assert_allclose(losses[0], losses[1], rtol=1e-5)
