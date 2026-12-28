"""Compress small AI models, run them in several engines and say whether they lose quality."""

import importlib
import logging
import os
import sys
import tempfile
import traceback
from tempfile import TemporaryDirectory
from typing import Any, cast

import typer

from edgeforge import registry
from edgeforge.contracts.engine import EngineError
from edgeforge.data import DatasetMissing
from edgeforge.experiment.build import Refused, WrongExperiment
from edgeforge.registry import PluginError
from edgeforge.serde import Unreadable
from edgeforge.store.files import CorruptFile

FAILED = 3  # 0, 1 and 2 are the answers of the gate, and no failure can be taken for one of them
EXPECTED = (Unreadable, WrongExperiment, Refused, PluginError, DatasetMissing, CorruptFile, EngineError, OSError)


def build() -> typer.Typer:
    """Commands are found by folder: adding one does not touch this file."""
    app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__, rich_markup_mode=None)
    for path in registry.modules("edgeforge.cli.commands").values():
        importlib.import_module(path).register(app)
    return app


def _run() -> int:
    try:
        return build()(standalone_mode=False) or 0
    except typer.TyperException as error:  # the order is not well written, and Typer knows how to explain it
        cast(Any, error).show()
    except EXPECTED as error:
        typer.echo(f"Error: {error}", err=True)
    except Exception:
        traceback.print_exc()
    return FAILED


def main() -> None:
    logging.basicConfig(format="%(message)s")  # to stderr: stdout only has answers
    logging.getLogger("edgeforge").setLevel(logging.INFO)
    with TemporaryDirectory(prefix="edgeforge-") as folder:
        # What a library leaves in the temporary folder goes away too: PyTorch makes one with the name of the user.
        os.environ["TMPDIR"] = tempfile.tempdir = folder
        code = _run()
    sys.exit(code)
