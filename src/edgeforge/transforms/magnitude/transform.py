"""Unstructured pruning by magnitude, retrained with the mask fixed."""

import time
from collections.abc import Mapping
from dataclasses import dataclass

import torch
from torch import nn

from edgeforge import serde
from edgeforge.contracts.arrays import Json
from edgeforge.contracts.artifact import ModelIdentity, Step
from edgeforge.contracts.compression import Control, Transform, TransformRequest, TransformResult
from edgeforge.contracts.family import FamilyInfo
from edgeforge.contracts.training import Budget, TorchBatch
from edgeforge.store import weights
from edgeforge.training.loop import fit


@dataclass(frozen=True, slots=True)
class Options:
    zeros: float  # part of each matrix

    def __post_init__(self) -> None:
        if not 0 < self.zeros < 1:
            raise ValueError("'zeros' must be a fraction between 0 and 1")


class MaskHook:
    def __init__(self, zeros: float) -> None:
        self.zeros, self.masks = zeros, dict[str, torch.Tensor]()

    def on_start(self, module: nn.Module, budget: Budget) -> None:
        for name, p in module.named_parameters():
            if p.ndim > 1:
                self.masks[name] = p.abs() > p.abs().flatten().kthvalue(max(1, int(self.zeros * p.numel()))).values
        self.after_step(module, 0)

    def loss(self, outputs: tuple[torch.Tensor, ...], batch: TorchBatch, task_loss: torch.Tensor) -> torch.Tensor:
        return task_loss

    def after_step(self, module: nn.Module, step: int) -> None:
        with torch.no_grad():
            for name, p in module.named_parameters():
                if name in self.masks:
                    p.mul_(self.masks[name])


class Magnitude:
    identity = ModelIdentity.DIFFERENT
    calibrates = False

    def refuses(self, family: FamilyInfo, parameters: Mapping[str, Json]) -> str | None:
        try:
            serde.rebuild(Options, dict(parameters))
        except serde.Unreadable as error:
            return str(error)
        return None

    def rebuild(self, module: nn.Module, parameters: Mapping[str, Json]) -> nn.Module:
        return module

    def apply(self, request: TransformRequest) -> TransformResult:
        zeros = serde.rebuild(Options, dict(request.parameters)).zeros
        started, source = time.time(), request.source
        module = weights.restore(request.family, source)
        record = fit(
            request.family,
            module,
            request.budget,
            seed=request.seed,
            device=request.device,
            hooks=(MaskHook(zeros),),
        )
        variant = weights.save(
            module,
            source.family,
            source.preset,
            request.workdir,
            started=started,
            identity=self.identity,
            transforms=(*source.transforms, Step("magnitude", request.parameters)),
            parents=(source.sha256,),
            seeds=(request.seed,),
        )
        return TransformResult(variant, record, Control(source, request.budget))


def create() -> Transform:
    return Magnitude()
