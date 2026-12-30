"""edgeforge infer: run an exported artifact on the examples of a file."""

import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, cast

import numpy as np
import typer

from edgeforge import registry
from edgeforge.contracts.arrays import Json, Tensor, TensorMap
from edgeforge.contracts.artifact import GraphInfo, Step
from edgeforge.contracts.engine import EngineError
from edgeforge.contracts.plugin import PluginKind
from edgeforge.contracts.variant import Device, DeviceKind
from edgeforge.store.files import open_artifact

STORED = "input."  # how the reference of an artifact names its inputs


def option(text: str) -> tuple[str, Json]:
    """Read `name=value`. A value that is not JSON is taken as it is."""
    name, separator, value = text.partition("=")
    if not separator:
        raise typer.BadParameter(f"'{text}' is not name=value")
    try:
        return name, cast(Json, json.loads(value))
    except json.JSONDecodeError:
        return name, value


def read(path: Path) -> dict[str, Tensor]:
    """Read the arrays of an .npz. Python objects are not read, because opening one would run what it says."""
    try:
        stored = np.load(path, allow_pickle=False)
        if isinstance(stored, np.lib.npyio.NpzFile):
            with stored:
                return {name: stored[name] for name in stored}
    except Exception as error:  # what NumPy, zipfile and its four ways of compressing raise has nothing in common
        raise typer.BadParameter(f"{path} cannot be read: {str(error) or type(error).__name__}") from error
    raise typer.BadParameter(f"{path} has a single array without a name: save it with numpy.savez")


def fitting(given: TensorMap, graph: GraphInfo) -> dict[str, Tensor]:
    """Return the inputs of the graph, or say which one does not fit and why."""
    if any(name.startswith(STORED) for name in given):
        given = {name.removeprefix(STORED): value for name, value in given.items() if name.startswith(STORED)}
    if (names := {spec.name for spec in graph.inputs}) != set(given):
        raise typer.BadParameter(f"the graph reads {', '.join(sorted(names))}, and the file has {', '.join(given)}")
    sizes: dict[str, int] = {}
    for spec in graph.inputs:
        found = given[spec.name]
        fits = len(found.shape) == len(spec.shape) and all(
            size == (sizes.setdefault(wanted, size) if isinstance(wanted, str) else wanted)
            for wanted, size in zip(spec.shape, found.shape, strict=True)
        )
        if found.dtype != spec.dtype or not fits:
            wanted = f"{spec.dtype}[{', '.join(map(str, spec.shape))}]"
            got = f"{found.dtype}[{', '.join(map(str, found.shape))}]"
            raise typer.BadParameter(f"'{spec.name}' must be {wanted}, not {got}")
    return dict(given)


def register(app: typer.Typer) -> None:
    @app.command()
    def infer(
        artifact: Annotated[Path, typer.Argument(help="The folder that `export` left")],
        inputs: Annotated[Path, typer.Argument(help="An .npz with an array for each input of the graph")],
        outputs: Annotated[Path, typer.Argument(help="The .npz to write, with an array for each output")],
        engine: Annotated[str, typer.Option(help="One of the engines that `doctor` lists")] = "onnxruntime",
        options: Annotated[list[str] | None, typer.Option("--option", help="Of the engine, as name=value")] = None,
        device: Annotated[DeviceKind, typer.Option(help="Where to run")] = DeviceKind.CPU,
        threads: Annotated[int, typer.Option(min=1, help="Of the engine")] = 1,
        graph: Annotated[str, typer.Option(help="One of the graphs of the model")] = "main",
    ) -> None:
        """Run an exported artifact on the examples of a file.

        The examples that every artifact brings in reference.npz are valid too.
        """
        opened, place = open_artifact(artifact), Device(device, threads)
        if not outputs.parent.is_dir():
            raise typer.BadParameter(f"there is no folder {outputs.parent}")
        if outputs.resolve().is_relative_to(artifact.resolve()):
            raise typer.BadParameter(f"{artifact} only has what its manifest names: write the answers out of it")
        if graph not in opened.graphs:
            raise typer.BadParameter(f"'{graph}' is not one of its graphs: {', '.join(opened.graphs)}")
        given = fitting(read(inputs), opened.graphs[graph])
        runner = registry.engine(Step(engine, dict(option(text) for text in options or ())))
        if reason := runner.refuses(opened, place, graph=graph):
            raise EngineError(f"{engine} refuses this file: {reason}")
        try:
            with TemporaryDirectory(prefix="edgeforge-") as workdir:
                if registry.card(PluginKind.ENGINE, engine).compiles:
                    opened = runner.prepare(opened, place, Path(workdir))
                with closing(runner.load(opened, place, graph=graph)) as session:
                    answer = session.run(given)
        except Exception as error:  # the file can come from anybody, and each library has its own errors
            raise EngineError(f"{engine} cannot run this file: {type(error).__name__}: {error}") from error
        with outputs.open("wb") as target:
            np.savez(target, allow_pickle=False, **answer)
        for name, value in answer.items():
            typer.echo(f"{name}: {value.dtype}[{', '.join(map(str, value.shape))}]")
