import numpy as np


class MultiDiscriminant:
    def __init__(self, *discriminants):
        self.discriminants = discriminants
        self.scores = {}

    def __call__(self, data, axis=-1):
        for func in self.discriminants:
            self.scores[func] = func(data, axis)

        time_slice = np.take(data, 0, axis=axis)
        return np.ones_like(time_slice, dtype=np.float32)
