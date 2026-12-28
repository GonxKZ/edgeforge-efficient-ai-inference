"""The only way to look at the test split: who is judged is written down before anybody looks.

The ledger goes into Git. It names cells and not only files, because a file that failed in one
engine could otherwise be tried again in the next one. Asking again for the same cells gives the
same key; any other question is refused, more examples included, because choosing after looking is
exactly what it prevents.
"""

import time
from collections.abc import Collection
from dataclasses import dataclass, replace
from pathlib import Path

from edgeforge import results, serde
from edgeforge.contracts.engine import CellSpec
from edgeforge.contracts.quality import GatePolicy, HoldoutPermit

LIMIT = 3


class HoldoutRefused(PermissionError):
    """Too many candidates, or the test split was already opened with other ones or other margins."""


@dataclass(frozen=True, slots=True)
class Ledger:
    family: str
    candidates: tuple[CellSpec, ...]
    references: tuple[CellSpec, ...]
    limit: int | None  # examples of each suite
    policy_sha256: str
    opened_at: str


def _ordered(cells: Collection[CellSpec]) -> tuple[CellSpec, ...]:
    return tuple({serde.fingerprint(cell): cell for cell in sorted(cells, key=lambda cell: cell.key)}.values())


def unlock(
    policy: GatePolicy,
    candidates: Collection[CellSpec],
    references: Collection[CellSpec],
    folder: Path,
    *,
    limit: int | None = None,
) -> HoldoutPermit:
    """Write who is going to be judged and with which margins, and only then give the key."""
    chosen, origin = _ordered(candidates), _ordered(references)
    if not 0 < len(chosen) <= LIMIT:
        raise HoldoutRefused(f"one to {LIMIT} candidates can be judged, not {len(chosen)}")
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    asked = Ledger(policy.family, chosen, origin, limit, serde.fingerprint(policy), now)
    known = results.load(folder, policy.family, Ledger)
    if known and replace(known[0], opened_at=now) != asked:
        raise HoldoutRefused(
            f"the test split of '{policy.family}' was opened on {known[0].opened_at} for another question"
        )
    path = folder / f"{policy.family}.json" if known else results.save(folder, policy.family, [asked])
    return HoldoutPermit(policy.family, path)


def check(permit: HoldoutPermit | None, cell: CellSpec) -> None:
    """Refuse a key made by hand, or made for another file or another engine."""
    if permit is None or permit.family != cell.family:
        raise HoldoutRefused("the test split needs its own permit")
    known = results.load(permit.ledger.parent, permit.ledger.stem, Ledger)
    if not known or cell not in (*known[0].candidates, *known[0].references):
        raise HoldoutRefused(f"the ledger does not name {cell.key}")
