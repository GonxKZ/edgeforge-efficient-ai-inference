"""Turn the records of an experiment into a table. It computes nothing that the records do not hold."""

from collections.abc import Mapping
from pathlib import Path

from edgeforge import results
from edgeforge.contracts.engine import EXACT, CellRecord, Fidelity, Outcome
from edgeforge.contracts.experiment import ExperimentSpec
from edgeforge.contracts.quality import GateDecision
from edgeforge.contracts.variant import DeviceKind, EngineSpec

HEADER = ("Variant", "Seed", "Engine", "What ran", "SQNR (dB)", "Loss", "Loss against its control", "Verdict")
LONGEST = 300  # of a message in the table; the records keep it whole


def exit_code(folder: Path) -> int:
    """0 if every variant is accepted, 1 if any is rejected and 2 if any lacks proof: also if it did not run."""
    spec = results.load(folder, "experiment", ExperimentSpec)[0]
    found = {d.cell.key: d.exit_code for d in results.load(folder, "decisions", GateDecision) if _by(d, spec)}
    asked = {variant.name for variant in spec.variants} - {spec.reference}
    cells = [record.cell for record in results.load(folder, "cells", CellRecord)]
    codes = {found.get(cell.key, 2) for cell in cells if cell.variant in asked}
    return 1 if 1 in codes else max(codes, default=2)


def _by(decision: GateDecision, spec: ExperimentSpec) -> bool:
    return decision.against.variant == spec.reference


def markdown(folder: Path) -> str:
    spec = results.load(folder, "experiment", ExperimentSpec)[0]
    decisions = results.load(folder, "decisions", GateDecision)
    cells = results.load(folder, "cells", CellRecord)
    found: dict[str, dict[str, GateDecision]] = {}
    for decision in decisions:
        found.setdefault(decision.cell.key, {})[decision.against.variant] = decision
    rows = [_row(cell, found.get(cell.cell.key, {}), spec.reference) for cell in cells]
    table = "\n".join(f"| {' | '.join(row)} |" for row in (HEADER, ["---"] * len(HEADER), *rows))
    parts = [f"# {spec.name}", f"Question: {spec.question}", table, *_notes(spec, cells, decisions[:1])]
    return "\n\n".join(parts) + "\n"


def _notes(spec: ExperimentSpec, cells: tuple[CellRecord, ...], first: tuple[GateDecision, ...]) -> list[str]:
    losses = [
        f"Loss: what is lost in `{check.name}` over {check.n} examples, with its {check.loss.confidence:.0%} interval. "
        f"A variant is accepted if the upper end stays below {check.margin:g}, and rejected if the lower end is above."
        for decision in first
        for check in decision.checks
    ]
    notes = [f"Answers from the {spec.split.value} split.", *losses]
    if cut := [f"`{check.name}`" for decision in first for check in decision.checks if check.n == spec.limit]:
        notes.append(f"Limited by the experiment to {spec.limit} examples of {', '.join(cut)}.")
    sources = [label for cell in cells for label in cell.provenance.data.values()]
    if not sources or any(label.startswith("sample:") for label in sources):  # a made-up family declares no data
        notes.append("Made-up sample data: these numbers only show that the program works.")
    return notes


def _engine(target: EngineSpec) -> str:
    device, named = target.device, f"{target.name}: " if target.name else ""
    if target.engine.name == "simulated":
        return f"{named}simulated"
    place = f"{device.kind}:{device.index}" if device.kind is DeviceKind.CUDA else device.kind.value
    asked = "".join(f", {name}={value}" for name, value in target.engine.parameters.items())
    many = "s" if device.threads > 1 else ""
    return f"{named}{target.engine.name} ({place}, {device.threads} thread{many}{asked})"


def _decibels(found: Fidelity | None) -> str:
    if found is None:
        return "-"
    return "exact" if found.sqnr_db == EXACT else f"{found.sqnr_db:.1f}"


def _loss(decision: GateDecision | None) -> str:
    if decision is None:
        return "-"
    several = len(decision.checks) > 1
    return ", ".join(
        f"{check.name} " * several + f"{check.loss.value:+.4f} [{check.loss.lower:+.4f}, {check.loss.upper:+.4f}]"
        for check in decision.checks
    )


def _ran(record: CellRecord) -> str:
    found, why = record.fidelity, record.error
    if record.outcome is Outcome.WRONG and why is None and found is not None:
        right = found.sqnr_db if found.expected_db is None else found.expected_db
        why = f"{right:.1f} dB from what the file should answer"
    kernels = ", ".join(f"{count} {name}" for name, count in record.kernels.items())
    told = ", with ".join(part for part in (why, kernels) if part)
    told = told if len(told) <= LONGEST else f"{told[:LONGEST]}..."
    return f"{record.outcome.value}: {told}".removesuffix(": ")


def _row(record: CellRecord, against: Mapping[str, GateDecision], reference: str) -> list[str]:
    cell, origin = record.cell, against.get(reference)
    return [
        " ".join(part.replace("|", "\\|").split())
        for part in (
            cell.variant,
            str(cell.seed),
            _engine(cell.target),
            _ran(record),
            _decibels(record.fidelity),
            _loss(origin),
            _loss(against.get(f"{cell.variant}.control")),
            origin.verdict.value if origin else "reference" if cell.variant == reference else "-",
        )
    ]
