from typing import List, Optional, Sequence, Union

import numpy as np
import scared
from numpy.typing import ArrayLike, NDArray
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import NotFittedError


class LDA(scared.Preprocess):
    """Preprocess that projects traces with `LinearDiscriminantAnalysis`.

    LDA is supervised, but a SCAred preprocess only receives traces. Fit the
    projection on labelled profiling traces with :meth:`fit` before using it in a
    container; calling an unfitted instance raises ``NotFittedError``.

    Labels may be 1-D (one model) or 2-D with one column per word, e.g. per key
    byte. In the 2-D case one model is fitted per selected word and their
    projections are concatenated, ``n_components`` columns per word in ``words``
    order, so a single CPA run can attack every word.

    LDA leaves the sign of each component arbitrary. With numeric labels, such as
    Hamming weights, each component is flipped to correlate positively with its
    labels so that CPA scores keep their sign. Keeping it matters: with a
    sign-insensitive discriminant a key and its complement can score identically.

    Args:
        n_components: Number of discriminant components to keep per word, at most
            ``min(n_classes - 1, n_samples)``. ``None`` keeps them all.
        words: Label columns to fit when labels are 2-D: an index or a sequence of
            indices. ``None`` (the default) fits every column.
        **lda_kwargs: Extra arguments forwarded to `LinearDiscriminantAnalysis`.
    """

    def __init__(
        self,
        n_components: Optional[int] = None,
        words: Optional[Union[int, Sequence[int]]] = None,
        **lda_kwargs,
    ) -> None:
        self.n_components = n_components
        self.words = words
        self.lda_kwargs = lda_kwargs
        self.ldas: List[LinearDiscriminantAnalysis] = []
        self.signs: List[NDArray[np.float64]] = []

    def fit(self, traces: ArrayLike, labels: ArrayLike) -> "LDA":
        """Fit the projection on profiling ``traces`` with one label row per trace."""
        labels = np.asarray(labels)
        if labels.ndim == 1:
            if self.words is not None:
                raise ValueError("`words` requires 2-D labels, one column per word.")
            labels = labels[:, None]
        elif labels.ndim != 2:
            raise ValueError(f"labels must be 1-D or 2-D, not {labels.ndim}-D.")

        words = (
            range(labels.shape[1]) if self.words is None else np.atleast_1d(self.words)
        )
        self.ldas, self.signs = [], []
        for word in words:
            y = labels[:, word]
            lda = LinearDiscriminantAnalysis(
                n_components=self.n_components, **self.lda_kwargs
            ).fit(traces, y)
            projected = lda.transform(traces)
            signs = np.ones(projected.shape[1])
            if np.issubdtype(y.dtype, np.number):
                cov = (projected - projected.mean(axis=0)).T @ (y - y.mean())
                signs[cov < 0] = -1
            self.ldas.append(lda)
            self.signs.append(signs)
        return self

    def __call__(self, traces: NDArray[np.float64]) -> NDArray[np.float64]:
        if not self.ldas:
            raise NotFittedError("LDA preprocess must be fitted before use.")
        return np.hstack(
            [lda.transform(traces) * s for lda, s in zip(self.ldas, self.signs)]
        )

    def __str__(self) -> str:
        return f"LDA - n_components={self.n_components}, words={self.words}"
