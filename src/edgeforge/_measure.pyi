from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

SAMPLE: np.dtype[np.void]

def reference_loop() -> int: ...
def run_closed(
    service: Callable[[int, int], object], count: int, *, clients: int = 1, reference_loop: bool = False
) -> NDArray[np.void]: ...
