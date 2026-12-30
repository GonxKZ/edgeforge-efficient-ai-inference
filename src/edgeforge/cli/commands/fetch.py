"""edgeforge fetch: bring the data that a family declares."""

from typing import Annotated

import typer

from edgeforge import registry
from edgeforge.contracts.plugin import PluginKind
from edgeforge.data import download, manifest
from edgeforge.settings import Folders


def register(app: typer.Typer) -> None:
    @app.command()
    def fetch(family: Annotated[str, typer.Argument(help="One of the families that `doctor` lists")]) -> None:
        """Download the data of a family and check every hash.

        The licence of each data set is shown before it is downloaded.
        """
        registry.card(PluginKind.FAMILY, family)
        wanted = manifest(family)
        if not wanted:
            typer.echo(f"{family} has nothing to download")
        for dataset in wanted.values():
            size = sum(f.size for f in dataset.files) / 1e6
            typer.echo(f"{dataset.name}: {size:.1f} MB, {dataset.license}, {dataset.homepage}")
            brought = download(dataset, Folders.from_environment().data)
            typer.echo(f"  {len(brought)} downloaded, {len(dataset.files) - len(brought)} already there")
