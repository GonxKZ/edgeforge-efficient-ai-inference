"""edgeforge compare: run one experiment file and print the table."""

from pathlib import Path
from typing import Annotated

import typer

from edgeforge import serde
from edgeforge.contracts.experiment import ExperimentSpec
from edgeforge.contracts.quality import GatePolicy
from edgeforge.contracts.variant import DeviceKind
from edgeforge.experiment.report import exit_code, markdown
from edgeforge.experiment.runner import run_experiment
from edgeforge.settings import Folders


def register(app: typer.Typer) -> None:
    @app.command()
    def compare(
        experiment: Annotated[Path, typer.Argument(help="Variants and engines: configs/experiments/*.toml")],
        policy: Annotated[Path, typer.Argument(help="How much quality can be lost: configs/quality/*.toml")],
        device: Annotated[DeviceKind, typer.Option(help="Where to train and to simulate")] = DeviceKind.CPU,
    ) -> None:
        """Compare the variants of an experiment with its reference.

        Exit code: 0 if all are accepted, 1 if any is rejected, 2 if any lacks proof and 3 if nothing was judged.
        """
        spec, rules = serde.load_toml(ExperimentSpec, experiment), serde.load_toml(GatePolicy, policy)
        folder = run_experiment(spec, rules, Folders.from_environment(), device=device)
        table = markdown(folder)
        (folder / "report.md").write_text(table, encoding="utf-8")
        typer.echo(table)
        raise typer.Exit(exit_code(folder))
