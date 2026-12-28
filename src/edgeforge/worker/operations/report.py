"""Say what the engine ran. Only for cells opened with trace."""

from dataclasses import dataclass

from edgeforge.contracts.engine import ExecutionReport
from edgeforge.contracts.worker import OpenCell


@dataclass(frozen=True, slots=True)
class Arguments:
    pass


def run(cell: OpenCell, arguments: Arguments) -> ExecutionReport:
    return cell.session.report()
