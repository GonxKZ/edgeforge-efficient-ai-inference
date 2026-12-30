"""edgeforge export: build one variant and leave its artifact in a folder."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import typer

from edgeforge import serde
from edgeforge.contracts.experiment import ExperimentSpec
from edgeforge.contracts.variant import DeviceKind
from edgeforge.experiment.build import Bench, check, made
from edgeforge.settings import Folders
from edgeforge.store.files import copy


def refuses(folder: Path) -> str | None:
    """Say why the artifact could not take the place of that folder at the end, after the training, or None."""
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        return f"{folder} is not empty"
    if folder.is_symlink() or folder.is_mount() or folder.resolve() == Path.cwd():
        return f"{folder} cannot be replaced: name a new one"
    above = next(path for path in folder.absolute().parents if path.exists())
    if not above.is_dir() or not os.access(above, os.W_OK | os.X_OK):
        return f"nothing can be written in {above}"
    return None


def register(app: typer.Typer) -> None:
    @app.command()
    def export(
        experiment: Annotated[Path, typer.Argument(help="The file that describes the variant")],
        variant: Annotated[str, typer.Argument(help="Its name in that file")],
        folder: Annotated[Path, typer.Argument(help="A folder that does not exist yet, or that is empty")],
        seed: Annotated[int | None, typer.Option(help="Without it, the first one of the experiment")] = None,
        device: Annotated[DeviceKind, typer.Option(help="Where to train")] = DeviceKind.CPU,
    ) -> None:
        """Build one variant and leave its artifact in a folder.

        The folder has the model, a manifest with the hash of every file, and sixteen examples with their answers.
        """
        spec, store = serde.load_toml(ExperimentSpec, experiment), Folders.from_environment().store
        asked = next((known for known in spec.variants if known.name == variant), None)
        if asked is None:
            raise typer.BadParameter(f"'{variant}' is not one of: {', '.join(v.name for v in spec.variants)}")
        if reason := refuses(folder):
            raise typer.BadParameter(reason)
        check(asked, device)
        store.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="work-", dir=store) as workdir:
            artifact, _ = made(Bench(store, Path(workdir), device), asked, spec.seeds[0] if seed is None else seed)
        copy(artifact, folder)
        typer.echo(f"{variant}: {', '.join(artifact.model_files)}, {artifact.size_bytes:,} bytes")
        typer.echo(f"  sha256 {artifact.sha256}")
        typer.echo(f"  {len(artifact.quantized)} of {len(artifact.layers)} layers quantized")
        for layer, reason in artifact.skipped.items():
            typer.echo(f"  {layer} left out: {reason}")
        typer.echo(f"Run it: edgeforge infer {folder} {folder / 'reference.npz'} answers.npz")
