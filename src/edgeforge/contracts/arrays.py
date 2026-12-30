"""Array and JSON aliases used at every boundary."""

from collections.abc import Callable, Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

type Json = bool | int | float | str | Sequence[Json] | Mapping[str, Json] | None
type Tensor = NDArray[np.generic]
type TensorMap = Mapping[str, Tensor]
type Predictor = Callable[[TensorMap], TensorMap]
