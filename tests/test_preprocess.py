import numpy as np
import pytest
import scared
from sklearn.preprocessing import Normalizer, QuantileTransformer, RobustScaler

from scared_contrib.dummy import generate_dummy_ths
from scared_contrib.preprocesses import LMSFilter, Transformer, WienerFilter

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
