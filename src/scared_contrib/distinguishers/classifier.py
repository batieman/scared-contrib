import logging as _logging

import numpy as _np
from scared.distinguishers import base, partitioned
from scared.utils.fast_astype import fast_astype as _fast_astype

logger = _logging.getLogger(__name__)


class _ClassifierBuildDistinguisherMixin(
    partitioned._PartitionnedDistinguisherBaseMixin
):
    """Build distinguisher mixin that trains a multi-class classifier incrementally.

    Training uses the estimator's ``partial_fit`` on each batch.
    """

    def _initialize_accumulators(self):
        """Set up class labels array required by partial_fit for online estimators."""
        # Partition values are the class labels
        # (e.g. 0..255 for a value model, 0..8 for a Hamming weight model)
        self.classes = _np.asarray(self.partitions, dtype=_np.int64)

    def _accumulate(self, traces, data):
        """Train classifier incrementally on each batch using partial_fit."""
        if not hasattr(self, "clf") or self.clf is None:
            raise base.DistinguisherError(
                "A model supporting `partial_fit` must be assigned to self.clf "
                "prior to building."
            )

        if not hasattr(self.clf, "partial_fit"):
            raise base.DistinguisherError(
                f"Model {self.clf.__class__.__name__} does not implement "
                "`partial_fit`. Use an online estimator like SGDClassifier, "
                "PassiveAggressiveClassifier, or MLPClassifier."
            )

        logger.debug("Executing partial_fit on incoming trace batch.")
        traces = _fast_astype(traces, self.precision)
        labels = data[:, 0]

        # Incrementally update model weights on streaming batch
        self.clf.partial_fit(traces, labels, classes=self.classes)

    def _compute(self):
        """Return the incrementally fitted classifier model."""
        return self.clf

    @property
    def _distinguisher_str(self):
        return "Incremental Multi-Class Classifier Build"

    def _check(self, traces, data):
        if data.shape[1] != 1:
            raise base.DistinguisherError(
                "Intermediate data for classifier attack must return only 1 word "
                f"after model, not {data.shape[1]}"
            )
        return super()._check(traces, data)


class _BaseClassifierAttackDistinguisherMixin(
    base.DistinguisherMixin, partitioned.PartitionedDistinguisherBase
):
    """Base matching distinguisher for trained multi-class classifiers."""

    def _initialize(self, traces, data):
        if not self.is_build:
            raise base.DistinguisherError(
                "Classifier model must be built before running matching phase."
            )

        # Check the trace length matches the classifier's expected feature count
        if (
            hasattr(self.clf, "n_features_in_")
            and traces.shape[1] != self.clf.n_features_in_
        ):
            raise base.DistinguisherError(
                f"Trace size for matching ({traces.shape[1]}) differs from trace "
                f"size used for building ({self.clf.n_features_in_})."
            )

        # Initialize scores vector based on key candidate guesses: shape (n_guesses,)
        self._scores = self._initialize_scores(data)

    def _compute(self):
        return self._scores


class ClassifierAttackDistinguisherMixin(_BaseClassifierAttackDistinguisherMixin):
    """Static classifier attack mixin.

    This mixin distinguisher proceeds to the matching phase once the classifier
    is built.
    """

    def _update(self, traces, data):
        """Count how many traces the classifier assigns to each partition."""
        predictions = self.clf.predict(traces)  # shape: (batch_size,)

        # Count how many traces are classified into each partition
        # matches shape: (batch_size, n_partitions)
        matches = predictions[:, None] == self.partitions[None, :]
        self._scores += _np.sum(matches, axis=0)

    def _initialize_scores(self, data):
        return _np.zeros(shape=(len(self.partitions),), dtype=self.precision)

    @property
    def _distinguisher_str(self):
        return "Classifier"


class ClassifierDPADistinguisherMixin(_BaseClassifierAttackDistinguisherMixin):
    """DPA classifier attack mixin.

    This mixin distinguisher proceeds to the matching phase once the classifier
    is built.
    """

    def _update(self, traces, data):
        """Map prediction confidence values across candidate key hypotheses.

        Traces shape: (batch_size, n_features)
        Data shape: (batch_size, n_guesses)
        """
        if hasattr(self.clf, "predict_log_proba"):
            preds = self.clf.predict_log_proba(traces)  # shape: (batch_size, n_classes)
        elif hasattr(self.clf, "decision_function"):
            preds = self.clf.decision_function(traces)  # shape: (batch_size, n_classes)
        else:
            preds = self.clf.predict_proba(traces)  # shape: (batch_size, n_classes)

        # Map hypothesis values to the classifier's output columns, which follow
        # clf.classes_ rather than the raw label values.
        columns = self._class_columns(data)

        # Index per-class scores by candidate guess values
        # batch_scores shape: (batch_size, n_guesses)
        batch_scores = _np.take_along_axis(preds, columns, axis=1)

        # Accumulate scores across the batch per key guess
        self._scores += _np.sum(batch_scores, axis=0)

    def _class_columns(self, data):
        """Return the classifier output column for each hypothesis value."""
        classes = _np.asarray(self.clf.classes_)
        columns = _np.searchsorted(classes, data)
        valid = columns < len(classes)
        valid[valid] = classes[columns[valid]] == data[valid]
        if not valid.all():
            unknown = _np.unique(data[~valid])
            raise base.DistinguisherError(
                f"Hypothesis values {unknown.tolist()} are not classes of the "
                f"trained classifier (classes: {classes.tolist()})."
            )
        return columns

    def _initialize_scores(self, data):
        return _np.zeros(shape=(data.shape[1],), dtype=self.precision)

    @property
    def _distinguisher_str(self):
        return "ClassifierDPA"
