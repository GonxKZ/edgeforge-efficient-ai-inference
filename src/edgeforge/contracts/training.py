"""One training loop for everything that trains, so that a variant and its control get the same budget."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol

from edgeforge.contracts.precision import DType

if TYPE_CHECKING:
    import torch
    from torch import nn


@dataclass(frozen=True, slots=True)
class Budget:
    steps: int
    batch_size: int
    learning_rate: float
    optimizer: Literal["adamw", "sgd"] = "adamw"
    schedule: Literal["cosine", "constant"] = "cosine"
    warmup_steps: int = 0
    weight_decay: float = 0.0
    autocast: DType = DType.BF16  # FP32 turns it off; FP16 also scales the loss


@dataclass(frozen=True, slots=True)
class TrainingRecord:
    budget: Budget
    seed: int
    device: str
    parameters: int
    examples_seen: int
    data_order_sha256: str  # must be the same in a variant and in its control
    loss_curve: tuple[tuple[int, float], ...]
    duration_s: float


@dataclass(frozen=True, slots=True)
class TorchBatch:
    inputs: "tuple[torch.Tensor, ...]"
    target: "torch.Tensor"


class TrainingHook(Protocol):
    """How a technique gets into the loop without copying it."""

    def on_start(self, module: "nn.Module", budget: Budget) -> None: ...

    def loss(self, outputs: "tuple[torch.Tensor, ...]", batch: TorchBatch, task_loss: "torch.Tensor") -> "torch.Tensor":
        """Return the loss to minimise. Distillation adds the teacher here."""
        ...

    def after_step(self, module: "nn.Module", step: int) -> None:
        """Run after the optimizer. Pruning applies its mask again here."""
        ...
