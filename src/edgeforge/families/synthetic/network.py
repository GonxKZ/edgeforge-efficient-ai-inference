"""The PyTorch half of the synthetic family."""

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from edgeforge.contracts.arrays import Predictor, TensorMap
from edgeforge.contracts.artifact import Checkpoint, TensorSpec
from edgeforge.contracts.family import GraphSource, ModelFamily
from edgeforge.contracts.precision import DType
from edgeforge.contracts.quality import HoldoutPermit, QualityTable, Split
from edgeforge.contracts.training import Budget, TorchBatch
from edgeforge.families.synthetic.family import examples


class TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU())
        self.body = nn.Sequential(nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.BatchNorm2d(16), nn.ReLU())
        self.head = nn.Linear(16, 4)

    def forward(self, image: Tensor) -> Tensor:
        return self.head(self.body(self.stem(image)).mean((2, 3)))


class TinyAttention(nn.Module):
    """One transformer block over sixteen patches: products with weights, products without them, and norms."""

    def __init__(self, width: int = 32, heads: int = 2) -> None:
        super().__init__()
        self.heads = heads
        self.embed = nn.Linear(16, width)
        self.position = nn.Parameter(torch.randn(16, width) * 0.02)
        self.before_attention, self.before_mix = nn.LayerNorm(width), nn.LayerNorm(width)
        self.query, self.key, self.value = nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.mix = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.head = nn.Linear(width, 4)

    def forward(self, image: Tensor) -> Tensor:
        patches = F.unfold(image, 4, stride=4).transpose(1, 2)
        x = self.embed(patches) + self.position
        seen = self.before_attention(x)
        query, key, value = (part(seen).unflatten(-1, (self.heads, -1)).transpose(1, 2) for part in self._parts())
        scores = (query @ key.transpose(-1, -2) / query.shape[-1] ** 0.5).softmax(-1)
        x = x + self.output((scores @ value).transpose(1, 2).flatten(2))
        x = x + self.mix(self.before_mix(x))
        return self.head(x.mean(1))

    def _parts(self) -> tuple[nn.Module, ...]:
        return self.query, self.key, self.value


def predictor(module: nn.Module, device: str) -> Predictor:
    module = module.eval().to(device)

    def predict(inputs: TensorMap) -> TensorMap:
        with torch.inference_mode():
            return {"logits": module(torch.as_tensor(inputs["image"]).to(device)).float().cpu().numpy()}

    return predict


class SyntheticNetwork:
    def __init__(self, family: ModelFamily) -> None:
        self._family = family

    def pretrained(self, preset: str, folder: Path) -> Checkpoint | None:
        return None

    def build(self, preset: str, *, seed: int = 0) -> nn.Module:
        torch.manual_seed(seed)
        return {"tiny": TinyNet, "tiny-attention": TinyAttention}[preset]()

    def budget(self, preset: str) -> Budget:
        steps = {"tiny": 120, "tiny-attention": 600}[preset]
        return Budget(steps=steps, batch_size=64, learning_rate=0.01, autocast=DType.FP32)

    def training_batches(self, batch_size: int, *, seed: int, device: str) -> Iterator[TorchBatch]:
        image, label = (torch.from_numpy(part).to(device) for part in examples(Split.TRAIN))
        draw = np.random.default_rng(seed)
        while True:
            chosen = torch.from_numpy(draw.integers(0, len(label), batch_size)).to(device)
            yield TorchBatch((image[chosen],), label[chosen])

    def loss(self, outputs: tuple[Tensor, ...], batch: TorchBatch) -> Tensor:
        return F.cross_entropy(outputs[0], batch.target)

    def graphs(self, module: nn.Module) -> tuple[GraphSource, ...]:
        image = TensorSpec("image", "float32", ("batch", 1, 16, 16))
        return (
            GraphSource(
                "main", module, (torch.zeros(2, 1, 16, 16),), (image,), (TensorSpec("logits", "float32", ("batch", 4)),)
            ),
        )

    def evaluate(
        self,
        suite: str,
        module: nn.Module,
        split: Split,
        *,
        device: str,
        limit: int | None = None,
        reference: nn.Module | None = None,
        permit: HoldoutPermit | None = None,
    ) -> QualityTable:
        other = None if reference is None else predictor(reference, device)
        return self._family.evaluate(
            suite, predictor(module, device), split, batch_size=256, limit=limit, reference=other, permit=permit
        )
