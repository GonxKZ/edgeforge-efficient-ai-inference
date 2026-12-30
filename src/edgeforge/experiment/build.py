"""From a variant of an experiment to its artifact, making only what the store does not hold yet."""

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import cast

from edgeforge import registry, results, serde
from edgeforge.contracts.arrays import Json
from edgeforge.contracts.artifact import Artifact, Checkpoint, ModelIdentity, Step
from edgeforge.contracts.compression import Control, RecipeRequest, TransformRequest
from edgeforge.contracts.family import ModelFamily
from edgeforge.contracts.plugin import PluginKind
from edgeforge.contracts.precision import Precision
from edgeforge.contracts.training import Budget, TrainingRecord
from edgeforge.contracts.variant import DeviceKind, VariantSpec
from edgeforge.store.files import keep, open_artifact, place, recall, remember

LOG = logging.getLogger(__name__)
FLOAT = Step("onnx_float")


class WrongExperiment(ValueError):
    """The file asks for something that cannot be done, and it is known before starting."""


class Refused(ValueError):
    """A recipe or a technique says that it does not do what the variant asks."""


@dataclass(frozen=True, slots=True)
class Bench:
    """Where things are made and where they are kept."""

    store: Path
    workdir: Path  # it goes away with the run
    device: DeviceKind = DeviceKind.CPU
    training: Path | None = None  # leaves here the record of every training that the experiment uses


def check(variant: VariantSpec, device: DeviceKind) -> None:
    """Refuse what nobody has here, such as a name with a typo. A recipe that says no is a result, not a mistake."""
    info = registry.family(variant.family).info
    if variant.preset not in info.presets:
        raise WrongExperiment(f"'{variant.preset}' is not a network of '{info.name}': {', '.join(info.presets)}")
    registry.card(PluginKind.RECIPE, variant.recipe.name)
    for step in variant.transforms:
        registry.card(PluginKind.TRANSFORM, step.name)
    if device is DeviceKind.CUDA:
        import torch

        if not torch.cuda.is_available():
            raise WrongExperiment("PyTorch finds no NVIDIA card here to train on")


def _tell(bench: Bench, checkpoint: Checkpoint, name: str) -> None:
    """Copy next to the results how a checkpoint was trained, also if another experiment trained it."""
    if bench.training is not None:
        for record in results.load(bench.store / "training", checkpoint.sha256, TrainingRecord):
            results.save(bench.training, name, [record])


def _key(kind: PluginKind, name: str, family: str, **request: object) -> str:
    """Name what is asked. Raising the revision of the component, or of the family, makes it again."""
    cards = {str(k): registry.card(k, n).revision for k, n in ((kind, name), (PluginKind.FAMILY, family))}
    return serde.fingerprint({**request, "component": f"{kind}/{name}", "family": family, "revisions": cards})


def _keep(bench: Bench, key: str, made: Checkpoint, record: TrainingRecord | None) -> Checkpoint:
    kept = keep(made, bench.store)
    if record is not None:
        results.save(bench.store / "training", kept.sha256, [record])
    return remember(bench.store, key, kept)


def original(bench: Bench, family: str, preset: str, seed: int) -> Checkpoint:
    """Return the downloaded weights, or train them once and keep them."""
    from edgeforge.store import weights
    from edgeforge.training.loop import fit

    model = registry.family(family)
    network = model.network()
    budget = network.budget(preset)
    key = _key(PluginKind.FAMILY, family, family, preset=preset, seed=seed, budget=budget)
    found = recall(bench.store, key, Checkpoint)
    if found is None:
        started, record = time.time(), None
        made = network.pretrained(preset, bench.workdir / key)
        if made is None:
            LOG.info("training %s, seed %d: %d steps", preset, seed, budget.steps)
            module = network.build(preset, seed=seed)
            record = fit(model, module, budget, seed=seed, device=bench.device)
            made = weights.save(module, family, preset, bench.workdir / key, started=started, seeds=(seed,))
        found = _keep(bench, key, made, record)
    _tell(bench, found, f"{preset}-s{seed}")
    return found


def _controlled(bench: Bench, control: Control, seed: int) -> Checkpoint:
    """Train without the technique. Techniques with the same start, budget and seed share one control."""
    from edgeforge.store import weights
    from edgeforge.training.loop import fit

    start, budget = control.start, control.budget
    if budget.steps == 0:
        return keep(start, bench.store)
    key = _key(PluginKind.FAMILY, start.family, start.family, control=start.sha256, seed=seed, budget=budget)
    if (known := recall(bench.store, key, Checkpoint)) is not None:
        return known
    LOG.info("training the control from %s, seed %d: %d steps", start.sha256[:8], seed, budget.steps)
    started, model = time.time(), registry.family(start.family)
    module = weights.restore(model, start)
    record = fit(model, module, budget, seed=seed, device=bench.device)
    made = weights.save(
        module,
        start.family,
        start.preset,
        bench.workdir / key,
        started=started,
        identity=ModelIdentity.DIFFERENT,
        transforms=start.transforms,
        parents=(start.sha256,),
        seeds=(seed,),
    )
    return _keep(bench, key, made, record)


def transformed(bench: Bench, variant: VariantSpec, seed: int) -> tuple[Checkpoint, Checkpoint | None]:
    """Apply the steps in order. The second checkpoint is the control of the last one that trains."""
    checkpoint, control = original(bench, variant.family, variant.preset, seed), None
    for position, step in enumerate(variant.transforms, start=1):
        checkpoint, twin = _transformed(bench, variant, step, checkpoint, seed)
        control = twin or control
        _tell(bench, checkpoint, f"{variant.name}-s{seed}-{position}-{step.name}")
    if control is not None:
        _tell(bench, control, f"control-{control.sha256[:8]}")
    return checkpoint, control


def _transformed(
    bench: Bench, variant: VariantSpec, step: Step, source: Checkpoint, seed: int
) -> tuple[Checkpoint, Checkpoint | None]:
    technique, family = registry.transform(step.name), registry.family(variant.family)
    calibration = variant.calibration if technique.calibrates else None
    asked = {"source": source.sha256, "step": step, "seed": seed, "calibration": calibration}
    key = _key(PluginKind.TRANSFORM, step.name, variant.family, **asked)
    twin_key = serde.fingerprint({"control of": key})
    known, twin = recall(bench.store, key, Checkpoint), recall(bench.store, twin_key, Checkpoint)
    if known is not None and (twin is not None or not (bench.store / "training" / f"{known.sha256}.json").exists()):
        return known, twin
    LOG.info("%s: %s, seed %d", variant.name, step.name, seed)
    own, budget = _split(family, variant.preset, step)
    request = TransformRequest(family, source, own, budget, calibration, seed, bench.device, bench.workdir / key)
    result = technique.apply(request)
    if result.control is not None:
        twin = remember(bench.store, twin_key, _controlled(bench, result.control, seed))
    return _keep(bench, key, result.variant, result.record), twin


def _split(family: ModelFamily, preset: str, step: Step) -> tuple[dict[str, Json], Budget]:
    """Take the changes to the budget of the preset, which every technique admits, out of its own parameters."""
    own = dict(step.parameters)
    changes, base = own.pop("budget", {}), serde.plain(family.network().budget(preset))
    if not isinstance(changes, Mapping):
        raise Refused(f"{step.name}: 'budget' is a table with the values that change")
    return own, serde.rebuild(Budget, {**cast(Mapping[str, Json], base), **changes})


def in_float(variant: VariantSpec) -> VariantSpec:
    return replace(variant, recipe=FLOAT, precision=Precision(), calibration=None, exceptions={})


def exported(bench: Bench, variant: VariantSpec, checkpoint: Checkpoint) -> Artifact:
    """Write the file of a checkpoint with the recipe of the variant. All of them start from the one in FP32."""
    base = None if variant.recipe == FLOAT else exported(bench, in_float(variant), checkpoint)
    wanted = replace(variant, name="", transforms=(), engines=())  # what does not change the file
    source = {"checkpoint": checkpoint.sha256, "base": base and base.sha256}
    key = _key(PluginKind.RECIPE, variant.recipe.name, variant.family, **source, variant=wanted)
    if (known := recall(bench.store, key, Artifact)) is not None:
        return known
    LOG.info("%s: writing the file with %s", variant.name, variant.recipe.name)
    request = RecipeRequest(
        variant=variant.name,
        family=registry.family(variant.family),
        checkpoint=checkpoint,
        precision=variant.precision,
        calibration=variant.calibration,
        exceptions=variant.exceptions,
        parameters=variant.recipe.parameters,
        workdir=bench.workdir / key,
        base=base,
    )
    return remember(bench.store, key, keep(registry.recipe(variant.recipe.name).build(request), bench.store))


def _agreed(variant: VariantSpec) -> None:
    """Ask the recipe and the techniques before training anything for them."""
    family = registry.family(variant.family)
    asked = [(variant.recipe.name, registry.recipe(variant.recipe.name).refuses(family.info, variant.precision))]
    for step in variant.transforms:
        own, _ = _split(family, variant.preset, step)
        asked.append((step.name, registry.transform(step.name).refuses(family.info, own)))
    for name, reason in asked:
        if reason is not None:
            raise Refused(f"{name}: {reason}")


def made(bench: Bench, variant: VariantSpec, seed: int) -> tuple[Artifact, tuple[Artifact, ...]]:
    """Return the file of a variant and, if it trained, those of its control: with the same recipe, and in FP32."""
    if variant.artifact is not None:
        given = open_artifact(place(bench.store, variant.artifact))
        if given.family != variant.family:
            raise Refused(f"the file is a model of '{given.family}', not of '{variant.family}'")
        return given, ()
    _agreed(variant)
    if (calibration := variant.calibration) is not None:
        variant = replace(variant, calibration=replace(calibration, draw=calibration.draw + seed))
    checkpoint, control = transformed(bench, variant, seed)
    mine = exported(bench, variant, checkpoint)
    if control is None:
        return mine, ()
    twin = exported(bench, variant, control)
    return mine, (twin,) if variant.recipe == FLOAT else (twin, exported(bench, in_float(variant), control))
