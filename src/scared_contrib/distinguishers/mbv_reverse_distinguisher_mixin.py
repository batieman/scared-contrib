import numpy as np
from numpy.typing import NDArray
from scared import PartitionedDistinguisherMixin


class MBVReverseDistinguisherMixin(PartitionedDistinguisherMixin):
    """A partitioned distinguisher mixin that computes the Maximum of
    Binned Variance (MBV)."""

    def _compute_metric(
        self,
        non_zero_indices: NDArray[np.int64],
        non_zero_counters: NDArray[np.int64],
        sums: NDArray[np.float64],
        sums_squared: NDArray[np.float64],
        number_non_zero: int,
    ) -> NDArray[np.float64]:
        averages = np.zeros((sums.shape[0], self.partitions.shape[0]))

        for j, p in enumerate(self.partitions):
            if p >= sums.shape[1]:
                # partition index does not exist in this batch
                averages[:, j] = 0
            else:
                averages[:, j] = sums[:, p] / non_zero_counters[p]

        return np.var(averages, axis=1)

    @property
    def _distinguisher_str(self) -> str:
        return "MBV"
