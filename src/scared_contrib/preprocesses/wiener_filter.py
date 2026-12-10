from typing import Tuple, Union

import numpy as np
import scared
import scipy.signal as signal
from numpy.typing import NDArray


class WienerFilter(scared.Preprocess):
    """Wraps `scipy.signal.wiener` as SCAred preprocess."""

    def __init__(self, filter_shape: Union[int, Tuple[int, ...]]) -> None:
        self.filter_shape: Union[int, Tuple[int, ...]] = filter_shape

    def __call__(self, traces: NDArray[np.float64]) -> NDArray[np.float64]:
        result: NDArray[np.float64] = signal.wiener(traces, mysize=self.filter_shape)
        return result

    def __str__(self) -> str:
        return f"Wiener Filter - {self.filter_shape}"
