import numpy as np
import pytest
import scared
from sklearn.exceptions import NotFittedError
from sklearn.preprocessing import Normalizer, QuantileTransformer, RobustScaler

from scared_contrib.dummy import generate_dummy_ths
from scared_contrib.preprocesses import LDA, LMSFilter, Transformer, WienerFilter

SEED = 0

# =====================================================================
# INTEGRATION & CPA VALIDATION TESTS
# =====================================================================


def test_transformer_preprocess(run_cpa_validation):
    ths = generate_dummy_ths(1000, 50, 8, seed=SEED)
    container = scared.Container(
        ths, preprocesses=[Transformer(RobustScaler()), Transformer(Normalizer())]
    )
    run_cpa_validation(container, ths.key[0])


@pytest.mark.filterwarnings("ignore:invalid value encountered in divide:RuntimeWarning")
def test_lms_filter_preprocess(run_cpa_validation):
    ths = generate_dummy_ths(3000, 50, 8, seed=SEED)
    container = scared.Container(
        ths,
        preprocesses=[LMSFilter(mu=0.1, n_taps=1)],
    )
    run_cpa_validation(container, ths.key[0])


def test_wiener_filter_preprocess(run_cpa_validation):
    ths = generate_dummy_ths(1000, 50, 8, seed=SEED)
    container = scared.Container(ths, preprocesses=[WienerFilter([1, 5])])
    run_cpa_validation(container, ths.key[0])


def _lda_profiling_set():
    profiling = generate_dummy_ths(2000, 50, 8, mode="rand", seed=SEED + 1)
    return profiling.samples[:], scared.HammingWeight()(profiling.ciphertext)


def test_lda_multi_byte_preprocess(run_cpa_validation):
    traces, labels = _lda_profiling_set()
    lda = LDA(n_components=1).fit(traces, labels)

    ths = generate_dummy_ths(1000, 50, 8, seed=SEED)
    container = scared.Container(ths, preprocesses=[lda])
    run_cpa_validation(container, ths.key[0])


@pytest.mark.parametrize("words", [3, [3]])
def test_lda_single_byte_preprocess(words):
    traces, labels = _lda_profiling_set()
    lda = LDA(n_components=1, words=words).fit(traces, labels)

    ths = generate_dummy_ths(1000, 50, 8, seed=SEED)
    container = scared.Container(ths, preprocesses=[lda])
    sf = scared.attack_selection_function(
        lambda plaintext, guesses: plaintext[:, None, :] ^ guesses[None, :, None],
        words=3,
    )
    attack = scared.CPAAttack(
        selection_function=sf, model=scared.HammingWeight(), discriminant=scared.nanmax
    )
    attack.run(container)
    assert np.nanargmax(attack.scores) == ths.key[0, 3]


def test_lda_output_shape():
    traces, labels = _lda_profiling_set()
    assert LDA(n_components=1).fit(traces, labels)(traces).shape == (2000, 8)
    assert LDA(n_components=2, words=[0, 5]).fit(traces, labels)(traces).shape == (
        2000,
        4,
    )
    assert LDA(n_components=1).fit(traces, labels[:, 0])(traces).shape == (2000, 1)


def test_lda_components_correlate_positively_with_labels():
    traces, labels = _lda_profiling_set()
    out = LDA(n_components=1).fit(traces, labels)(traces)
    for word in range(labels.shape[1]):
        assert np.corrcoef(out[:, word], labels[:, word])[0, 1] > 0


def test_lda_words_requires_2d_labels():
    traces, labels = _lda_profiling_set()
    with pytest.raises(ValueError):
        LDA(words=0).fit(traces, labels[:, 0])


def test_lda_unfitted_raises():
    with pytest.raises(NotFittedError):
        LDA()(np.random.default_rng(SEED).normal(size=(20, 5)))


def test_transformer_does_not_set_n_quantiles_on_other_transformers():
    scaler = RobustScaler()
    Transformer(scaler)(np.random.default_rng(SEED).normal(size=(20, 5)))
    assert not hasattr(scaler, "n_quantiles")


def test_transformer_caps_n_quantiles_to_batch_size():
    qt = QuantileTransformer()  # default n_quantiles=1000
    Transformer(qt)(np.random.default_rng(SEED).normal(size=(20, 5)))
    assert qt.n_quantiles == 20


def test_lms_filter_explicit_reference_filters_first_batch():
    traces = np.random.default_rng(SEED).normal(size=(4, 30))
    stateful = LMSFilter(mu=0.1, n_taps=2)
    assert stateful(traces) is traces  # first call only captures the reference

    explicit = LMSFilter(mu=0.1, n_taps=2, reference=traces[0])
    out = explicit(traces)
    assert out.shape == traces.shape
    assert not np.array_equal(out, traces)
