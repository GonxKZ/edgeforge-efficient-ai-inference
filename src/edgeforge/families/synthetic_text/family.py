"""A made-up language, for what images do not exercise: lengths, a cache, a shared word table and a continuous measure.

Each document speaks one of four dialects, given by its first word, and each word depends on the dialect
and on the word before. A model that does not look back cannot tell the dialects apart.
"""

import hashlib
from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from edgeforge.contracts.arrays import Predictor, Tensor, TensorMap
from edgeforge.contracts.engine import Session
from edgeforge.contracts.family import CalibrationSet, FamilyInfo, ModelFamily, Network
from edgeforge.contracts.precision import DType
from edgeforge.contracts.quality import HoldoutPermit, QualityTable, Split, SuiteSpec
from edgeforge.contracts.variant import CalibrationSpec
from edgeforge.quantize.calibration import stratified

WORDS, LENGTHS = 64, (16, 32)
HEADS, SIZE = 2, 16  # of the attention cache
DIALECTS = ("north", "south", "east", "west")
LIKELY = (0.6, 0.25, 0.1, 0.05)  # of the four words that can follow: 1.03 nats per word at best
DOCUMENTS = {Split.TRAIN: 4096, Split.VALIDATION: 400, Split.TEST: 400}
SUITE = SuiteSpec("next-word", "nll", "continuous", "lower", "difference", "nats", "dialect", "document")


def documents(split: Split) -> NDArray[np.int64]:
    follows = np.random.default_rng(13).integers(0, WORDS, (len(DIALECTS), WORDS, len(LIKELY)))
    draw = np.random.default_rng([13, list(Split).index(split)])
    dialect = draw.integers(0, len(DIALECTS), DOCUMENTS[split])
    words = [dialect]
    for _ in range(LENGTHS[-1]):
        words.append(follows[dialect, words[-1], draw.choice(len(LIKELY), len(dialect), p=LIKELY)])
    return np.stack(words, 1).astype(np.int64)


def _log_softmax(logits: Tensor) -> NDArray[np.float64]:
    wide = logits.astype(np.float64)
    wide -= wide.max(-1, keepdims=True)
    return wide - np.log(np.exp(wide).sum(-1, keepdims=True))


class SyntheticTextFamily:
    @property
    def info(self) -> FamilyInfo:
        presets = {"tiny-text": "one transformer block with a cache and a shared word table, 11.7 k parameters"}
        return FamilyInfo("synthetic_text", "language modelling", presets, (SUITE,), (), DType.FP32, LENGTHS)

    def inputs(self, *, graph: str = "main", batch: int, length: int | None, seed: int) -> TensorMap:
        """For "decode", one more word after a cache that holds the others."""
        draw, long = np.random.default_rng(seed), length or LENGTHS[-1]
        if graph == "main":
            return {"words": draw.integers(0, WORDS, (batch, long))}
        past = draw.normal(0, 1, (2, batch, HEADS, long - 1, SIZE)).astype(np.float32)
        return {"words": draw.integers(0, WORDS, (batch, 1)), "past_key": past[0], "past_value": past[1]}

    def whole(self, graph: str, session: Session) -> Predictor:
        if graph == "main":
            return session.run

        def predict(inputs: TensorMap) -> TensorMap:
            words, found = inputs["words"], list[Tensor]()
            key = value = np.zeros((len(words), HEADS, 0, SIZE), np.float32)
            half, length = words.shape[1] // 2, words.shape[1]
            for start, end in pairwise((0, *range(half, length + 1))):
                answer = session.run({"words": words[:, start:end], "past_key": key, "past_value": value})
                key, value = answer["present_key"], answer["present_value"]
                found.append(answer["logits"])
            return {"logits": np.concatenate(found, 1)}

        return predict

    def calibration(self, spec: CalibrationSpec, *, batch_size: int) -> CalibrationSet:
        words = documents(Split.TRAIN)[:, :-1]
        chosen = stratified(spec, words[:, 0])
        batches = tuple({"words": words[chosen[i : i + batch_size]]} for i in range(0, len(chosen), batch_size))
        return CalibrationSet(spec, chosen, batches, hashlib.sha256(words[chosen].tobytes()).hexdigest())

    def evaluate(
        self,
        suite: str,
        predict: Predictor,
        split: Split,
        *,
        batch_size: int,
        limit: int | None = None,
        reference: Predictor | None = None,
        permit: HoldoutPermit | None = None,
    ) -> QualityTable:
        if suite != SUITE.name:
            raise ValueError(f"'{suite}' is not a suite of this family")
        if split is Split.TEST and permit is None:
            raise PermissionError("the test split needs a permit")
        words = documents(split)[:limit]
        loss, distance = np.zeros(len(words)), np.zeros(len(words))
        for i in range(0, len(words), batch_size):
            given, wanted = words[i : i + batch_size, :-1], words[i : i + batch_size, 1:, None]
            found = _log_softmax(predict({"words": given})["logits"])
            loss[i : i + batch_size] = -np.take_along_axis(found, wanted, -1).sum((1, 2))
            if reference is not None:
                right = _log_softmax(reference({"words": given})["logits"])
                distance[i : i + batch_size] = (np.exp(right) * (right - found)).sum((1, 2))
        row = np.arange(len(words))
        return QualityTable(
            suite=SUITE,
            split=split,
            data_sha256=hashlib.sha256(words.tobytes()).hexdigest(),
            example=row,
            value=loss,
            weight=np.full(len(words), float(LENGTHS[-1])),
            group=words[:, 0].astype(np.int32),
            cluster=row.astype(np.int32),
            group_names=DIALECTS,
            answer=None,
            extra={} if reference is None else {"kl": distance},
        )

    def baselines(self, suite: str, split: Split, *, permit: HoldoutPermit | None = None) -> Mapping[str, QualityTable]:
        seen = np.bincount(documents(Split.TRAIN)[:, 1:].ravel(), minlength=WORDS) + 1

        def frequency(inputs: TensorMap) -> TensorMap:
            return {"logits": np.broadcast_to(np.log(seen / seen.sum()), (*inputs["words"].shape, WORDS))}

        return {"word-frequency": self.evaluate(suite, frequency, split, batch_size=256, permit=permit)}

    def write_sample(self, data: Path) -> None:
        """Nothing to write: the documents are drawn on the fly."""

    def network(self) -> Network:
        from edgeforge.families.synthetic_text.network import SyntheticTextNetwork

        return SyntheticTextNetwork(self)


def create() -> ModelFamily:
    return SyntheticTextFamily()
