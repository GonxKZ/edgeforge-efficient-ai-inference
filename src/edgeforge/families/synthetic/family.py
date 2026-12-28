"""A family without downloads: small images with stripes in one of four directions."""

import hashlib
from collections.abc import Mapping
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from edgeforge.contracts.arrays import Predictor, TensorMap
from edgeforge.contracts.engine import Session
from edgeforge.contracts.family import CalibrationSet, FamilyInfo, ModelFamily, Network
from edgeforge.contracts.precision import DType
from edgeforge.contracts.quality import HoldoutPermit, QualityTable, Split, SuiteSpec
from edgeforge.contracts.variant import CalibrationSpec
from edgeforge.quantize.calibration import stratified

CLASSES = ("horizontal", "vertical", "rising", "falling")
SIZES = {Split.TRAIN: 2048, Split.VALIDATION: 1000, Split.TEST: 1000}
SUITE = SuiteSpec("stripes", "accuracy", "binary", "higher", "difference", "points", "class", "example")


def examples(split: Split) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    draw = np.random.default_rng([7, list(Split).index(split)])
    label = draw.integers(0, 4, SIZES[split])
    y, x = np.mgrid[0:16, 0:16].astype(np.float32)
    axis = np.stack([y, x, (x + y) / np.sqrt(2), (x - y) / np.sqrt(2)])[label]
    wave = np.sin(axis * draw.uniform(0.9, 1.4, (len(label), 1, 1)) + draw.uniform(0, 6.28, (len(label), 1, 1)))
    image = wave + draw.normal(0, 1.1, wave.shape)
    return image[:, None].astype(np.float32), label.astype(np.int64)


class SyntheticFamily:
    @property
    def info(self) -> FamilyInfo:
        presets = {
            "tiny": "two convolutions and one linear layer, 1.4 k parameters",
            "tiny-attention": "one transformer block over sixteen patches, 9.7 k parameters",
        }
        return FamilyInfo("synthetic", "image classification", presets, (SUITE,), (), DType.FP32, ())

    def inputs(self, *, graph: str = "main", batch: int, length: int | None, seed: int) -> TensorMap:
        return {"image": np.random.default_rng(seed).normal(0, 1, (batch, 1, 16, 16)).astype(np.float32)}

    def whole(self, graph: str, session: Session) -> Predictor:
        return session.run

    def calibration(self, spec: CalibrationSpec, *, batch_size: int) -> CalibrationSet:
        image, label = examples(Split.TRAIN)
        chosen = stratified(spec, label)
        batches = tuple({"image": image[chosen[i : i + batch_size]]} for i in range(0, len(chosen), batch_size))
        return CalibrationSet(spec, chosen, batches, hashlib.sha256(image[chosen].tobytes()).hexdigest())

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
        image, label = (part[:limit] for part in examples(split))
        answer = np.concatenate(
            [
                predict({"image": image[i : i + batch_size]})["logits"].argmax(-1)
                for i in range(0, len(image), batch_size)
            ]
        )
        row = np.arange(len(label))
        return QualityTable(
            suite=SUITE,
            split=split,
            data_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
            example=row,
            value=(answer == label).astype(np.float64),
            weight=np.ones(len(label)),
            group=label.astype(np.int32),
            cluster=row.astype(np.int32),
            group_names=CLASSES,
            answer=answer,
            extra={},
        )

    def baselines(self, suite: str, split: Split, *, permit: HoldoutPermit | None = None) -> Mapping[str, QualityTable]:
        def majority(inputs: TensorMap) -> TensorMap:
            return {"logits": np.tile(np.eye(4)[0], (len(inputs["image"]), 1))}

        return {"majority-class": self.evaluate(suite, majority, split, batch_size=256, permit=permit)}

    def write_sample(self, data: Path) -> None:
        """Nothing to write: the images are drawn on the fly."""

    def network(self) -> Network:
        from edgeforge.families.synthetic.network import SyntheticNetwork

        return SyntheticNetwork(self)


def create() -> ModelFamily:
    return SyntheticFamily()
