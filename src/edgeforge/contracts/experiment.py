"""One file in `configs/experiments/` answers one question, from training to the verdict."""

import re
from dataclasses import dataclass

from edgeforge.contracts.measurement import MeasurementClass, Scenario
from edgeforge.contracts.quality import Split
from edgeforge.contracts.variant import EngineSpec, VariantSpec


@dataclass(frozen=True, slots=True)
class ExperimentSpec:
    """The runner builds only what the store does not hold yet, so an interrupted run goes on where it was."""

    name: str
    question: str  # "H4": the hypothesis of docs/metodologia.md it was written for
    reference: str  # the variant that the others are compared with
    variants: tuple[VariantSpec, ...]
    engines: tuple[EngineSpec, ...] = ()  # empty: only `simulated`, that is, quality measured in PyTorch
    seeds: tuple[int, ...] = (0,)  # every variant is repeated with each one; the first one is what gets published
    suites: tuple[str, ...] = ()  # besides the ones of the policy: they inform and do not decide
    split: Split = Split.VALIDATION  # TEST asks `quality.holdout` for the key, which it gives once
    reference_engine: str | None = None  # label of one of `engines`; empty: each engine is compared with itself
    limit: int | None = None  # at most these examples of each suite; the report names the ones that reach it
    batch: int = 8  # for quality and fidelity: an engine can fail from the second example on
    scenarios: tuple[Scenario, ...] = ()  # empty: nothing is timed
    measurement: MeasurementClass = MeasurementClass.COMPARISON
    rounds: int = 12  # processes per variant, in shuffled order; the reference goes twice

    def __post_init__(self) -> None:
        """Names become folders, files and rows, and a mistake here must not wait for the training to show up."""
        names = [variant.name for variant in self.variants]
        if not re.fullmatch(r"[\w-]+(/[\w-]+)*", self.name, re.ASCII):
            raise ValueError(f"'{self.name}' must be letters, digits, '-' and '_', with '/' between folders")
        if wrong := [name for name in names if not re.fullmatch(r"[\w-]+", name, re.ASCII)]:
            raise ValueError(f"'{wrong[0]}' must be letters, digits, '-' and '_'")
        if len(set(names)) < len(names) or self.reference not in names:
            raise ValueError("every variant needs its own name, and the reference must be one of them")
        if not self.seeds or len(set(self.seeds)) < len(self.seeds):
            raise ValueError("there must be at least one seed, and none twice")
        if min(self.batch, self.rounds, 1 if self.limit is None else self.limit) < 1:
            raise ValueError("batch, rounds and limit are at least one")
