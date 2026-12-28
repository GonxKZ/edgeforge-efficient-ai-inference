"""Decide with the answers of each example, never with the difference between two averages."""

import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from edgeforge import serde
from edgeforge.contracts.engine import CellSpec
from edgeforge.contracts.quality import CheckResult, GateDecision, GatePolicy, QualityTable, SuiteSpec, Verdict
from edgeforge.quality.noninferiority import NotPaired, tango


@dataclass(frozen=True, slots=True)
class Scored:
    """What one cell answered to every suite of the policy."""

    cell: CellSpec
    tables: Mapping[str, QualityTable]
    baselines: Mapping[str, Mapping[str, QualityTable]] = field(default_factory=dict[str, Mapping[str, QualityTable]])


def refuses(policy: GatePolicy, suites: Iterable[SuiteSpec]) -> str | None:
    """Say why this gate cannot judge those measures with that policy, or None. Ask before training anything."""
    known = {suite.name: suite for suite in suites}
    for asked in policy.suites:
        if asked.suite not in known:
            return f"the policy asks for '{asked.suite}', and there is only: {', '.join(known)}"
        if known[asked.suite].kind != "binary":
            return f"'{asked.suite}' is a continuous measure, and for now only right or wrong answers can be judged"
        if not 0 < asked.equivalent <= asked.acceptable < 1:
            return f"the margins of '{asked.suite}' are fractions, the narrow one first: 0.01 is one point"
        if asked.worst_group is not None:
            return f"for now nothing judges the worst group, and '{asked.suite}' has a limit for it"
    return "for now nothing compares with the simple methods of the policy" if policy.baselines else None


def decide(policy: GatePolicy, reference: Scored, variant: Scored, *, judged_together: int = 1) -> GateDecision:
    """Accept only what is proved to lose less than the margin. No proof means no publication."""
    if reason := refuses(policy, [table.suite for table in variant.tables.values()]):
        raise ValueError(reason)
    checks: list[CheckResult] = []
    for suite in policy.suites:
        if suite.suite not in reference.tables:
            raise NotPaired(f"the reference has no answers for '{suite.suite}'")
        left, right, alpha = reference.tables[suite.suite], variant.tables[suite.suite], policy.alpha / judged_together
        checks.append(tango(left, right, name=suite.suite, margin=suite.acceptable, alpha=alpha, power=policy.power))
    accepted = all(check.verdict is Verdict.ACCEPTED for check in checks)
    limits = {suite.suite: suite.equivalent for suite in policy.suites}
    grade = None if not accepted else "equivalent" if _within(checks, limits) else "acceptable"
    first = next(iter(variant.tables.values()))
    return GateDecision(
        cell=variant.cell,
        against=reference.cell,
        policy_sha256=serde.fingerprint(policy),
        data_sha256={name: table.data_sha256 for name, table in variant.tables.items()},
        split=first.split,
        grade=grade,
        checks=tuple(checks),
        judged_together=judged_together,
        decided_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )


def _within(checks: Sequence[CheckResult], limits: Mapping[str, float]) -> bool:
    return all(check.loss.upper < limits[check.name] for check in checks)
