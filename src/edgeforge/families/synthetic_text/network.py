"""The PyTorch half of the made-up language."""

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
from edgeforge.families.synthetic_text.family import HEADS, LENGTHS, SIZE, WORDS, documents


class TinyText(nn.Module):
    """One transformer block that writes word by word. The last layer reads the word table again."""

    def __init__(self) -> None:
        super().__init__()
        width = HEADS * SIZE
        self.words, self.places = nn.Embedding(WORDS, width), nn.Embedding(LENGTHS[-1], width)
        self.before_attention, self.before_mix, self.after = (nn.LayerNorm(width) for _ in range(3))
        self.query, self.key, self.value = nn.Linear(width, width), nn.Linear(width, width), nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.mix = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.head = nn.Linear(width, WORDS, bias=False)
        self.head.weight = self.words.weight

    def forward(
        self, words: Tensor, past_key: Tensor | None = None, past_value: Tensor | None = None
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        before = 0 if past_key is None else past_key.shape[2]
        place = torch.arange(before, before + words.shape[1], device=words.device)
        x = self.words(words) + self.places(place)
        seen = self.before_attention(x)
        query, key, value = (
            part(seen).unflatten(-1, (HEADS, SIZE)).transpose(1, 2) for part in (self.query, self.key, self.value)
        )
        if past_key is not None and past_value is not None:
            key, value = torch.cat((past_key, key), 2), torch.cat((past_value, value), 2)
        later = torch.arange(key.shape[2], device=words.device) > place[:, None]
        scores = (query @ key.transpose(-1, -2) / SIZE**0.5).masked_fill(later, -torch.inf).softmax(-1)
        x = x + self.output((scores @ value).transpose(1, 2).flatten(2))
        x = x + self.mix(self.before_mix(x))
        logits = self.head(self.after(x))
        return logits if past_key is None else (logits, key, value)


def predictor(module: nn.Module, device: str) -> Predictor:
    module = module.eval().to(device)

    def predict(inputs: TensorMap) -> TensorMap:
        with torch.inference_mode():
            return {"logits": module(torch.as_tensor(inputs["words"]).to(device)).float().cpu().numpy()}

    return predict


class SyntheticTextNetwork:
    def __init__(self, family: ModelFamily) -> None:
        self._family = family

    def pretrained(self, preset: str, folder: Path) -> Checkpoint | None:
        return None

    def build(self, preset: str, *, seed: int = 0) -> nn.Module:
        torch.manual_seed(seed)
        return {"tiny-text": TinyText}[preset]()

    def budget(self, preset: str) -> Budget:
        return Budget(steps=600, batch_size=64, learning_rate=0.01, autocast=DType.FP32)

    def training_batches(self, batch_size: int, *, seed: int, device: str) -> Iterator[TorchBatch]:
        words = torch.from_numpy(documents(Split.TRAIN)).to(device)
        draw = np.random.default_rng(seed)
        while True:
            chosen = words[torch.from_numpy(draw.integers(0, len(words), batch_size)).to(device)]
            yield TorchBatch((chosen[:, :-1],), chosen[:, 1:])

    def loss(self, outputs: tuple[Tensor, ...], batch: TorchBatch) -> Tensor:
        return F.cross_entropy(outputs[0].flatten(0, 1), batch.target.flatten())

    def graphs(self, module: nn.Module) -> tuple[GraphSource, ...]:
        words = TensorSpec("words", "int64", ("batch", "length"))
        logits = TensorSpec("logits", "float32", ("batch", "length", WORDS))
        past = [TensorSpec(f"past_{part}", "float32", ("batch", HEADS, "past", SIZE)) for part in ("key", "value")]
        present = [TensorSpec(f"present_{p}", "float32", ("batch", HEADS, "total", SIZE)) for p in ("key", "value")]
        given = torch.zeros(2, 5, dtype=torch.long)
        cache = (torch.zeros(2, HEADS, 7, SIZE), torch.zeros(2, HEADS, 7, SIZE))  # two tensors, never one twice
        carry = {"present_key": "past_key", "present_value": "past_value"}
        return (
            GraphSource("main", module, (given,), (words,), (logits,)),
            GraphSource("decode", module, (given, *cache), (words, *past), (logits, *present), carry),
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
