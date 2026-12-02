"""Output-specific empirical descriptors, always W, mm/min, g/min."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted


class ProcessFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, approach='A', output='Height'):
        self.approach = approach
        self.output = output

    def fit(self, X, y=None):
        self._validate(X)
        self.n_features_in_ = 3
        return self

    def _validate(self, X):
        X = check_array(X, dtype=float)
        if X.shape[1] != 3 or np.any(X <= 0):
            raise ValueError('Expected positive P (W), V (mm/min), F (g/min).')
        if self.approach not in ('A', 'B') or self.output not in ('Height', 'Width', 'Penetration'):
            raise ValueError('Unknown approach or output.')
        return X

    def transform(self, X):
        check_is_fitted(self, 'n_features_in_')
        X = self._validate(X)
        if self.approach == 'A':
            return X.copy()
        p, v, f = X.T
        values = {'Height': p / v * f**0.25,
                  'Width': p / v**(1 / 3),
                  'Penetration': p * v * f**(-0.125)}
        return values[self.output].reshape(-1, 1)
