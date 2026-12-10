import numpy as np
import scared


class ReverseAttack:
    """Wraps implementation of `scared.analysis.base.BaseReverse`
    to get high leakage points."""

    def __init__(
        self, rev_attack: scared.BaseReverse, c: scared.Container, num_points: int
    ):
        self._ra = rev_attack
        self._c = c
        self._num_points = num_points

    def process(self):
        self._ra.run(self._c)
        argsort_results = np.argsort(self._ra.results, axis=1)
        self.points = argsort_results[:, -1 * self._num_points :] + self._c.frame.start
