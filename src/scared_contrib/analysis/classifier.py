import logging

from scared import container as _container
from scared import distinguishers
from scared import selection_functions as _sf
from scared.analysis import BasePartitionedAttack, BasePartitionedReverse

from scared_contrib.distinguishers.classifier import (
    ClassifierAttackDistinguisherMixin,
    ClassifierDPADistinguisherMixin,
    _ClassifierBuildDistinguisherMixin,
)

logger = logging.getLogger(__name__)


class _ClassifierBuildAnalysis(
    BasePartitionedReverse, _ClassifierBuildDistinguisherMixin
):
    """Internal reverse analysis orchestrating classifier training."""

    def __init__(self, clf=None, *args, **kwargs):
        # Extract and assign clf to the distinguisher instance
        self.clf = clf
        # Forward remaining valid scared analysis arguments to super
        super().__init__(*args, **kwargs)


class BaseClassifierAttack(BasePartitionedAttack):
    """Base attack orchestrating classifier model building and matching execution."""

    def __init__(
        self,
        clf,
        container_building,
        selection_function,
        reverse_selection_function,
        model,
        convergence_step=None,
        partitions=None,
        precision="float32",
    ):
        super().__init__(
            selection_function=selection_function,
            model=model,
            precision=precision,
            discriminant=lambda scores: scores,
            convergence_step=convergence_step,
        )
        self._init_clf(
            clf=clf,
            partitions=partitions,
            reverse_selection_function=reverse_selection_function,
            container_building=container_building,
        )

    def build(self):
        """Run the reverse profiling pass and store the trained classifier."""
        logger.debug(f"Build analysis object: {self._build_analysis}.")
        self._build_analysis.run(self.container_building)
        # Partitions may have been inferred from the building data
        self.partitions = self._build_analysis.partitions
        # Retrieve trained estimator from the build distinguisher mixin
        trained_clf = self._build_analysis.compute()

        # Assign trained model back to the attack instance
        self.clf = trained_clf
        self.is_build = True

    def _init_clf(
        self, clf, partitions, reverse_selection_function, container_building
    ):
        """Initialize partition parameters and build analysis object."""
        distinguishers.partitioned._set_partitions(self, partitions)

        if not isinstance(container_building, _container.Container):
            raise TypeError(
                "ClassifierAttack must be instantiated with a `Container` instance "
                "for building phase."
            )
        self.container_building = container_building

        self._build_analysis = _ClassifierBuildAnalysis(
            selection_function=reverse_selection_function,
            clf=clf,
            model=self.model,
            partitions=self.partitions,
            precision=self.precision,
        )

        self.is_build = False


class ClassifierAttack(BaseClassifierAttack, ClassifierAttackDistinguisherMixin):
    """Static classifier attack using a identity-like target matching function."""

    def __init__(
        self,
        clf,
        container_building,
        reverse_selection_function,
        model,
        convergence_step=None,
        partitions=None,
        precision="float32",
        selection_function=None,
    ):

        @_sf.base.attack_selection_function
        def identity(**kwargs):
            return kwargs[next(iter(kwargs))]

        super().__init__(
            selection_function=identity,
            clf=clf,
            model=model,
            precision=precision,
            convergence_step=convergence_step,
            container_building=container_building,
            reverse_selection_function=reverse_selection_function,
            partitions=partitions,
        )

        self.selection_function = lambda **kwargs: kwargs[list(kwargs.keys())[0]]


class ClassifierDPAAttack(BaseClassifierAttack, ClassifierDPADistinguisherMixin):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if not isinstance(self.selection_function.words, int):
            raise _sf.base.SelectionFunctionError(
                "Selection function for ClassifierDPA attack must return only 1 word "
                "of intermediate data. `selection_function.words` attribute must thus "
                f"be an integer, not {self.selection_function.words}."
            )
