import numpy as np
import pytest
import scared
from sklearn.linear_model import SGDClassifier

from scared_contrib.analysis import ClassifierAttack, ClassifierDPAAttack
from scared_contrib.dummy import generate_dummy_ths

SEED = 1


def test_classifier_dpa_attack():
    # 1. Generate profiling and attack trace sets
    ths_profiling = generate_dummy_ths(20000, 50, 8, seed=SEED)
    ths_attack = generate_dummy_ths(500, 50, 8, seed=SEED + 1)

    assert ths_profiling is not None
    assert ths_attack is not None

    container_building = scared.Container(ths_profiling)
    container_attack = scared.Container(ths_attack)

    # 2. Define profiling (reverse) and attack selection functions
    # Select target byte 0 from both plaintext and key
    @scared.attack_selection_function(words=0)
    def sf(plaintext, guesses):
        return plaintext[:, None, :] ^ guesses[None, :, None]

    @scared.reverse_selection_function(words=0)
    def rsf(plaintext, key):
        return plaintext ^ key

    clf = SGDClassifier(loss="log_loss", random_state=SEED)

    # 3. Instantiate and build the ClassiferDPAAttack instance
    sgd_dpa = ClassifierDPAAttack(
        clf=clf,
        container_building=container_building,
        reverse_selection_function=rsf,
        selection_function=sf,
        model=scared.HammingWeight(),
        convergence_step=250,
    )

    # Execute profiling (model training)
    sgd_dpa.build()
    assert sgd_dpa.is_build
    assert hasattr(sgd_dpa, "clf") and sgd_dpa.clf is not None

    # 4. Execute matching phase against the attack container
    sgd_dpa.run(container_attack)

    # 5. Assertions
    assert sgd_dpa.results is not None
    assert sgd_dpa.scores is not None
    assert sgd_dpa.scores.shape == (256,)  # 256 candidate keys for 1 byte target

    # Verify convergence traces were logged properly
    assert sgd_dpa.convergence_traces is not None
    assert sgd_dpa.convergence_traces.shape == (
        256,
        2,
    )  # 500 traces / 250 step = 2 evaluation steps

    # Verify that the highest score correctly identifies the true key byte
    predicted_key = np.argmax(sgd_dpa.scores)
    assert predicted_key == ths_attack.key[0, 0]


def test_analysis_all_exports():
    import scared_contrib.analysis as analysis

    assert set(analysis.__all__) == {
        "MBVReverse",
        "ClassifierAttack",
        "ClassifierDPAAttack",
    }
    for name in analysis.__all__:
        assert hasattr(analysis, name)


def test_classifier_static_attack():
    """Static attack: scores count traces classified into each partition."""
    ths_profiling = generate_dummy_ths(20000, 50, 8, seed=SEED)
    ths_attack = generate_dummy_ths(2000, 50, 8, mode="same", seed=SEED + 1)

    @scared.reverse_selection_function(words=0)
    def rsf(plaintext, key):
        return plaintext ^ key

    attack = ClassifierAttack(
        clf=SGDClassifier(loss="log_loss", random_state=SEED),
        container_building=scared.Container(ths_profiling),
        reverse_selection_function=rsf,
        model=scared.HammingWeight(),
    )
    attack.build()
    assert attack.is_build

    attack.run(scared.Container(ths_attack))

    n_partitions = len(attack.partitions)
    assert attack.scores.shape == (n_partitions,)
    # Every trace is assigned to exactly one partition
    assert attack.scores.sum() == len(ths_attack)


def test_classifier_dpa_maps_hypotheses_through_classes():
    """DPA scores must index classifier columns via clf.classes_, not raw values."""
    from scared_contrib.distinguishers.classifier import ClassifierDPADistinguisherMixin

    class _Clf:
        classes_ = np.array([2, 5, 7])

        def predict_log_proba(self, traces):
            # Column j holds value 10 * classes_[j] for every trace
            return np.tile(10.0 * self.classes_, (len(traces), 1))

    mixin = ClassifierDPADistinguisherMixin.__new__(ClassifierDPADistinguisherMixin)
    mixin.clf = _Clf()
    data = np.array([[5, 7, 2], [2, 2, 5]])
    mixin._scores = np.zeros(3)
    mixin._update(np.zeros((2, 4)), data)
    np.testing.assert_array_equal(mixin._scores, [50 + 20, 70 + 20, 20 + 50])

    with pytest.raises(scared.distinguishers.DistinguisherError):
        mixin._update(np.zeros((2, 4)), np.array([[3], [5]]))
