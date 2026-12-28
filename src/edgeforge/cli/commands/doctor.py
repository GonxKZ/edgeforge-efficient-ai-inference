"""edgeforge doctor: which components can run here, and what the others lack."""

import typer

from edgeforge import registry
from edgeforge.contracts.plugin import PluginKind


def register(app: typer.Typer) -> None:
    @app.command()
    def doctor() -> None:
        """List every component and the modules that it still needs."""
        for kind in PluginKind:
            typer.echo(kind)
            for name, lacks in registry.available(kind).items():
                state = f"needs {', '.join(lacks)}" if lacks else "ready"
                typer.echo(f"  {name:<16} {state:<8} {registry.card(kind, name).summary}")
