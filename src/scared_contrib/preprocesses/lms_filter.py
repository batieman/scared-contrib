from typing import Optional

import numpy as np
import scared
from numpy.typing import NDArray


class LMSFilter(scared.Preprocess):
    """Preprocess that applies a least mean squares (LMS) adaptive filter.

    Each trace is filtered so that it tracks a desired reference signal ``d``.

    If ``reference`` is given, it is used as ``d`` and every batch is filtered.

    If ``reference`` is ``None`` (the default), the filter is stateful: on its first
    call it stores the first trace of that batch as ``d`` and returns that batch
    **unfiltered**. Every later batch is filtered against that stored reference.

    Args:
        mu: Adaptation step size.
        n_taps: Number of FIR taps.
        reference: Optional 1-D reference signal, one value per sample.
    """

    def __init__(
        self,
        mu: float,
        n_taps: int,
        reference: Optional[NDArray[np.float64]] = None,
    ):
        self.mu = mu
        self.n_taps = n_taps
        self.d: Optional[NDArray[np.float64]] = (
            None if reference is None else np.asarray(reference)
        )

    def __call__(self, traces: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.d is None:
            self.d = traces[0, :]
            return traces

        n_signals, n_samples = traces.shape

        # One weight vector per trace
        weights = np.zeros((n_signals, self.n_taps))
        filtered_signal = np.zeros((n_signals, n_samples))

        for i in range(self.n_taps, n_samples):
            # Build input matrix: one FIR input per trace
            # Shape: (n_traces, n_taps)
            x = traces[:, i - self.n_taps : i][:, ::-1]

            # Filter output for all traces
            # y shape: (n_traces,)
            y = np.sum(weights * x, axis=1)

            # Error per trace
            error = self.d[i] - y

            # LMS weight update (vectorized across traces)
            weights += self.mu * error[:, None] * x

            filtered_signal[:, i] = y

        return filtered_signal

    def __str__(self) -> str:
        return f"LMS Filter - mu={self.mu}, n_taps={self.n_taps}"
