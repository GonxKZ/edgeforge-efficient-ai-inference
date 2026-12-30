"""Score the open cell with one suite and leave the answers in a file."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from edgeforge.contracts.arrays import Predictor, TensorMap
from edgeforge.contracts.engine import NotFinite
from edgeforge.contracts.quality import HoldoutPermit, Split
from edgeforge.contracts.worker import OpenCell
from edgeforge.quality import holdout
from edgeforge.quality.tables import save


@dataclass(frozen=True, slots=True)
class Arguments:
    suite: str
    split: Split
    target: str
    limit: int | None = None
    permit: HoldoutPermit | None = None


@dataclass(frozen=True, slots=True)
class Written:
    path: str
    examples: int


def _finite(predict: Predictor) -> Predictor:
    """Refuse the answers that are not numbers: `argmax` gives them a class, and some would count as right."""

    def asked(inputs: TensorMap) -> TensorMap:
        answer = predict(inputs)
        if wrong := [name for name, value in answer.items() if not np.isfinite(value).all()]:
            raise NotFinite(f"the engine does not answer with finite numbers: {', '.join(wrong)}")
        return answer

    return asked


def run(cell: OpenCell, arguments: Arguments) -> Written:
    if arguments.split is Split.TEST:
        holdout.check(arguments.permit, cell.spec)
    table = cell.family.evaluate(
        arguments.suite,
        _finite(cell.family.whole(cell.spec.graph, cell.session)),
        arguments.split,
        batch_size=cell.spec.batch,
        limit=arguments.limit,
        permit=arguments.permit,
    )
    save(table, Path(arguments.target))
    return Written(arguments.target, len(table.value))
