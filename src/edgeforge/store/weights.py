"""Save a module as a checkpoint, and rebuild it with the steps that changed its shape."""

import time
from pathlib import Path

from safetensors import torch as safetensors
from torch import nn

from edgeforge import provenance, registry
from edgeforge.contracts.artifact import Checkpoint, ModelIdentity, Step
from edgeforge.contracts.family import ModelFamily
from edgeforge.store.files import record


def save(
    module: nn.Module,
    family: str,
    preset: str,
    folder: Path,
    *,
    started: float | None = None,
    identity: ModelIdentity = ModelIdentity.SAME,
    transforms: tuple[Step, ...] = (),
    parents: tuple[str, ...] = (),
    seeds: tuple[int, ...] = (0,),
) -> Checkpoint:
    folder.mkdir(parents=True, exist_ok=True)
    safetensors.save_model(module, str(folder / "weights.safetensors"))  # writes a shared weight only once
    stamp = provenance.stamp(parents=parents, seeds=seeds, started=started or time.time())
    return Checkpoint(family, preset, identity, folder, (record(folder, "weights.safetensors"),), transforms, stamp)


def rebuild(family: ModelFamily, checkpoint: Checkpoint) -> nn.Module:
    """Return the network with the shape that its transforms left, and weights that mean nothing yet."""
    module = family.network().build(checkpoint.preset)
    for step in checkpoint.transforms:
        module = registry.transform(step.name).rebuild(module, step.parameters)
    return module


def restore(family: ModelFamily, checkpoint: Checkpoint) -> nn.Module:
    module = rebuild(family, checkpoint)
    safetensors.load_model(module, checkpoint.root / "weights.safetensors")
    return module.eval()
