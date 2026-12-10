import scared
from sklearn.base import TransformerMixin
from sklearn.preprocessing import QuantileTransformer


class Transformer(scared.Preprocess):
    """Wraps scikit-learn transformers as SCAred preprocess."""

    def __init__(self, transformer: TransformerMixin):
        self.transformer: TransformerMixin = transformer

    def __call__(self, traces, **fit_kwargs):
        # QuantileTransformer cannot use more quantiles than there are samples
        if isinstance(self.transformer, QuantileTransformer):
            self.transformer.set_params(
                n_quantiles=min(self.transformer.n_quantiles, len(traces))
            )
        return self.transformer.fit_transform(traces, **fit_kwargs)

    def __str__(self):
        return str(self.transformer)
