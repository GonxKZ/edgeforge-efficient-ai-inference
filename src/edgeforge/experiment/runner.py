"""Build the variants, look at what each engine really ran, score it and decide.

One experiment is a sequence of small steps. What is slow to make stays in the store as soon as it ends, so a run
that was cut starts again where it was, and a broken cell never stops the others.
"""

import logging
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory

from edgeforge import provenance, registry, results, serde
from edgeforge.contracts.arrays import Json
from edgeforge.contracts.artifact import Artifact, Step
from edgeforge.contracts.engine import (
    CellRecord,
    CellSpec,
    EngineInfo,
    ExecutionReport,
    Fidelity,
    NotFinite,
    Outcome,
    classify,
)
from edgeforge.contracts.experiment import ExperimentSpec
from edgeforge.contracts.plugin import PluginKind
from edgeforge.contracts.precision import DType
from edgeforge.contracts.quality import GateDecision, GatePolicy, HoldoutPermit, QualityTable, Split
from edgeforge.contracts.variant import DeviceKind, EngineSpec, VariantSpec
from edgeforge.data import declared
from edgeforge.experiment import build
from edgeforge.experiment.build import Bench, WrongExperiment
from edgeforge.quality import gate, holdout
from edgeforge.quality.gate import Scored
from edgeforge.quality.tables import load, save
from edgeforge.quantize.params import load_params
from edgeforge.settings import Folders
from edgeforge.store.files import open_checkpoint, place
from edgeforge.worker.client import WorkerClient, WorkerDied, WorkerError
from edgeforge.worker.operations import fidelity
from edgeforge.worker.operations.evaluate import Written

LOG = logging.getLogger(__name__)
USABLE = (Outcome.NATIVE, Outcome.PARTIAL, Outcome.CONVERTED, Outcome.UNVERIFIED, Outcome.SIMULATED)
SIMULATED = EngineSpec(Step("simulated"))


@dataclass(frozen=True, slots=True)
class Run:
    spec: ExperimentSpec
    policy: GatePolicy
    folders: Folders
    device: DeviceKind

    @property
    def target(self) -> Path:
        return self.folders.results / self.spec.name

    @property
    def engines(self) -> Mapping[str, EngineSpec]:
        return {target.label: target for target in self.spec.engines or (SIMULATED,)}


@dataclass(frozen=True, slots=True)
class Item:
    """One file to judge: a variant, or the control of a variant that trains."""

    name: str
    seed: int
    variant: VariantSpec
    against: tuple[str, ...]  # names of what it is compared with
    artifact: Artifact | None = None
    error: str = ""


def _lacks(target: EngineSpec) -> tuple[str, ...]:
    """Name what an engine needs and is not here. PyTorch imitates, so `simulated` lacks nothing."""
    if target.engine.name == SIMULATED.engine.name:
        return ()
    registry.card(PluginKind.ENGINE, target.engine.name)  # a name that nobody has is a mistake, not something missing
    return registry.available(PluginKind.ENGINE)[target.engine.name]


def _info(target: EngineSpec) -> EngineInfo:
    if target.engine.name == SIMULATED.engine.name or _lacks(target):
        return EngineInfo(target.engine.name, {}, {}, (), (), {}, "none")
    return registry.engine(target.engine).info


def check(run: Run) -> None:
    """Refuse now what would otherwise fail after hours of training."""
    spec, policy = run.spec, run.policy
    if (families := {variant.family for variant in spec.variants}) != {policy.family}:
        raise WrongExperiment(f"the policy is for '{policy.family}', and the variants, of: {', '.join(families)}")
    if reason := gate.refuses(policy, registry.family(policy.family).info.suites):
        raise WrongExperiment(reason)
    if spec.split is Split.TRAIN:
        raise WrongExperiment("the networks learned from the 'train' split: compare them in 'validation' or in 'test'")
    if spec.suites or spec.scenarios:
        raise WrongExperiment("for now only the measures of the policy are taken: leave 'suites' and 'scenarios' out")
    for variant in spec.variants:
        build.check(variant, run.device)
    named = {name for variant in spec.variants for name in variant.engines} | {spec.reference_engine}
    if len(run.engines) < len(spec.engines) or named - {None, *run.engines}:
        raise WrongExperiment(f"the labels of the engines must be unique and known: {', '.join(run.engines)}")
    for target in run.engines.values():
        _info(target)  # its options are read here


def told(error: Exception) -> str:
    """What the records say of an error: the worker already gives the name of its own."""
    return provenance.public(str(error) if isinstance(error, WorkerError) else f"{type(error).__name__}: {error}")


def items(run: Run, bench: Bench, variant: VariantSpec, seed: int) -> tuple[Item, ...]:
    """Give the file of a variant and those of its control, if it trained."""
    origin = () if variant.name == run.spec.reference else (run.spec.reference,)
    try:
        mine, controls = build.made(bench, variant, seed)
    except Exception as error:  # whatever stops a recipe is a result of the experiment, with its message
        LOG.info("%s: %s", variant.name, told(error))
        return (Item(variant.name, seed, variant, origin, error=told(error)),)
    names = [f"{variant.name}.control", f"{variant.name}.control-fp32"][: len(controls)]
    return (
        Item(variant.name, seed, variant, (*origin, *names[:1]), mine),
        *(Item(name, seed, variant, origin, twin) for name, twin in zip(names, controls, strict=True)),
    )


def cells(run: Run, found: Sequence[Item]) -> Iterator[tuple[Item, str, CellSpec]]:
    """Give every file with each engine that has to run it."""
    for label, target in run.engines.items():
        for item in found:
            if not item.variant.engines or label in item.variant.engines:
                sha256 = "" if item.artifact is None else item.artifact.sha256
                family, batch = item.variant.family, run.spec.batch
                yield item, label, CellSpec(item.name, family, sha256, target, batch=batch, seed=item.seed)


def candidates(run: Run, asked: Sequence[tuple[Item, str, CellSpec]]) -> list[CellSpec]:
    """Give the cells that somebody could choose and publish: neither the original nor a control."""
    names = {variant.name for variant in run.spec.variants} - {run.spec.reference}
    return [cell for item, _, cell in asked if item.artifact is not None and cell.variant in names]


def _permit(run: Run, asked: Sequence[tuple[Item, str, CellSpec]]) -> HoldoutPermit | None:
    if run.spec.split is not Split.TEST:
        return None
    chosen, folder = candidates(run, asked), run.folders.results / "holdout"
    references = [cell for item, _, cell in asked if item.artifact is not None and cell not in chosen]
    return holdout.unlock(run.policy, chosen, references, folder, limit=run.spec.limit)


def judged(run: Run, item: Item, cell: CellSpec, permit: HoldoutPermit | None) -> tuple[CellRecord, Scored | None]:
    """Write down what ran in a cell and how long it took and, if its answer makes sense, score it."""
    started, names = time.time(), registry.family(cell.family).info.datasets
    stamp = provenance.stamp(
        started=started,
        parents=(cell.artifact,) if cell.artifact else (),
        seeds=(item.seed,),
        data={name: declared(cell.family, name, run.folders.data).label for name in names},
        config_sha256=serde.fingerprint(run.spec),
    )
    asked = item.variant.precision if item.artifact is None else item.artifact.declared
    blank = CellRecord(cell, asked, Outcome.UNTESTED, {}, {}, {}, 0, None, None, _info(cell.target), stamp)
    seen, scored = _opened(run, item, blank, permit)
    return replace(seen, provenance=replace(stamp, duration_s=round(time.time() - started, 3))), scored


def _opened(run: Run, item: Item, blank: CellRecord, permit: HoldoutPermit | None) -> tuple[CellRecord, Scored | None]:
    """Open the cell with the trace on and then ask it every example. Whatever stops it is its result."""
    cell, artifact, seen = blank.cell, item.artifact, blank
    if artifact is None:
        return replace(blank, outcome=Outcome.REJECTED, error=item.error), None
    if lacks := _lacks(cell.target):
        return replace(blank, error=f"it needs {', '.join(lacks)}, not installed in this environment"), None
    try:
        if cell.target.engine.name == SIMULATED.engine.name:
            seen, tables = _imitated(run, blank, artifact, permit)
            return seen, Scored(cell, tables)
        seen = _traced(run, blank, artifact)
        if seen.outcome not in USABLE:
            return seen, None
        return seen, Scored(cell, {s.suite: _answers(run, cell, s.suite, permit) for s in run.policy.suites})
    except WorkerDied as error:
        return replace(seen, outcome=Outcome.CRASHED, error=told(error)), None
    except Exception as error:  # the same as with a recipe: the message is the result
        wrong = isinstance(error, WorkerError) and error.kind == NotFinite.__name__
        return replace(seen, outcome=Outcome.WRONG if wrong else Outcome.REJECTED, error=told(error)), None


def _traced(run: Run, record: CellRecord, artifact: Artifact) -> CellRecord:
    target = record.cell.target
    if reason := registry.engine(target.engine).refuses(artifact, target.device, graph=record.cell.graph):
        return replace(record, outcome=Outcome.REJECTED, error=reason)
    with WorkerClient(record.cell, store=run.folders.store, trace=True) as worker:
        found = worker.call("fidelity", {}, Fidelity)
        report = worker.call("report", {}, ExecutionReport)
    kernels = [f"{o.kernel}[{o.compute}]" for o in report.operators if o.kind in ("conv", "matmul", "attention")]
    return replace(
        record,
        outcome=classify(report, found, minimum_sqnr_db=run.policy.minimum_sqnr_db, left_out=len(artifact.skipped)),
        compute_share={d.value: s for d in DType if (s := report.share(d))},
        weight_share={d.value: s for d in DType if (s := report.share(d, of="weights"))},
        kernels={name: kernels.count(name) for name in sorted(set(kernels))},
        inserted_conversions=sum(o.kind == "convert" for o in report.operators),
        fidelity=found,
    )


def _saved(run: Run, cell: CellSpec, suite: str) -> Path:
    return run.target / "answers" / f"{cell.key}-{suite}.npz"


def _answers(run: Run, cell: CellSpec, suite: str, permit: HoldoutPermit | None) -> QualityTable:
    """Ask every example of the split, in a process that is not being traced."""
    path = _saved(run, cell, suite)
    with WorkerClient(cell, store=run.folders.store) as worker:
        arguments: dict[str, Json] = {"suite": suite, "split": run.spec.split, "target": str(path)}
        worker.call("evaluate", {**arguments, "limit": run.spec.limit, "permit": serde.plain(permit)}, Written)
    return load(path)


def _imitated(
    run: Run, record: CellRecord, artifact: Artifact, permit: HoldoutPermit | None
) -> tuple[CellRecord, Mapping[str, QualityTable]]:
    """Ask PyTorch, with the arithmetic of the file: the same checkpoint, the same scales."""
    import torch

    from edgeforge.export.onnx import answers, prepared
    from edgeforge.quantize.simulate import simulate

    torch.backends.cudnn.allow_tf32 = False  # on by itself in convolutions, and the reference must be true FP32
    cell, spec, family = record.cell, run.spec, registry.family(artifact.family)
    if spec.split is Split.TEST:
        holdout.check(permit, cell)
    params = load_params(artifact.root / "quantization.npz") if artifact.quantized else {}
    network, parent = family.network(), open_checkpoint(place(run.folders.store, artifact.provenance.parents[0]))
    module = simulate(prepared(family, parent), params, artifact.declared.compute)
    source, tables = network.graphs(module)[0], dict[str, QualityTable]()
    found = fidelity.compare(artifact, lambda inputs: answers(source, inputs, device=run.device), batch=cell.batch)
    for suite in run.policy.suites:
        tables[suite.suite] = network.evaluate(
            suite.suite, module, spec.split, device=run.device, limit=spec.limit, permit=permit
        )
        save(tables[suite.suite], _saved(run, cell, suite.suite))
    return replace(record, outcome=Outcome.SIMULATED, fidelity=found), tables


def decisions(
    run: Run, scored: Mapping[tuple[str, int, str], Scored], found: Sequence[Item], *, together: int
) -> Iterator[GateDecision]:
    """Compare each file with the original and with its control, in the same engine unless the spec names another."""
    against = {(item.name, item.seed): item.against or (item.name,) for item in found}
    for (name, seed, label), mine in scored.items():
        for origin in against[name, seed]:
            home = run.spec.reference_engine if origin == run.spec.reference else None
            other = scored.get((origin, seed, home or label))
            if other is not None and other is not mine:
                yield gate.decide(run.policy, other, mine, judged_together=together)


def run_experiment(
    spec: ExperimentSpec, policy: GatePolicy, folders: Folders, *, device: DeviceKind = DeviceKind.CPU
) -> Path:
    """Run every cell and return the folder with the records. `edgeforge.experiment.report` reads them."""
    run = Run(spec, policy, folders, device)
    check(run)
    for folder in (folders.store, run.target):  # if they cannot be written, it is known before training
        folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="work-", dir=folders.store) as workdir:
        bench = Bench(folders.store, Path(workdir), device, run.target / "training")
        found = [item for seed in spec.seeds for variant in spec.variants for item in items(run, bench, variant, seed)]
    asked = list(cells(run, found))
    permit = _permit(run, asked)
    together = len(candidates(run, asked)) if spec.split is Split.TEST else 1
    records: list[CellRecord] = []
    scored: dict[tuple[str, int, str], Scored] = {}
    for item, label, cell in asked:
        record, answers = judged(run, item, cell, permit)
        LOG.info("%s in %s, seed %d: %s", item.name, label, item.seed, record.outcome)
        records.append(record)
        if answers is not None:
            scored[item.name, item.seed, label] = answers
    results.save(run.target, "experiment", [spec])
    results.save(run.target, "cells", records)
    results.save(run.target, "decisions", list(decisions(run, scored, found, together=together)))
    return run.target
