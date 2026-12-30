"""The worker process, with the engines of the tests next to the real ones."""

from pathlib import Path

import edgeforge.engines
from edgeforge.worker.__main__ import main

if __name__ == "__main__":
    edgeforge.engines.__path__.append(str(Path(__file__).parent / "engines"))
    main()
