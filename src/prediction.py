"""Domain-aware predictions, separate from internal model analysis."""

import numpy as np
from scipy.spatial import Delaunay

from .preprocessing import INPUTS


class DesignDomain:
    """Convex hull of supplied points, scaled to avoid unit imbalance."""

    def __init__(self, df):
        self.points = df[INPUTS].to_numpy(float)
        self.low = self.points.min(axis=0)
        self.high = self.points.max(axis=0)
        self.span = self.high - self.low
        if np.any(self.span == 0):
            raise ValueError('Three varying input dimensions are required.')
        self.hull = Delaunay((self.points - self.low) / self.span)

    def contains(self, X):
        points = np.atleast_2d(np.asarray(X, dtype=float))
        finite = np.isfinite(points).all(axis=1)
        valid = np.zeros(len(points), dtype=bool)
        valid[finite] = self.hull.find_simplex(
            (points[finite] - self.low) / self.span, tol=1e-9
        ) >= 0
        return valid


def predict_checked(model, X, domain):
    points = np.atleast_2d(np.asarray(X, dtype=float))
    if not domain.contains(points).all():
        raise ValueError(
            'Outside the sampled convex hull: prediction blocked.'
        )
    values = model.predict(points)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(
            'Model returned nonphysical geometry; prediction withheld.'
        )
    return values


def predict_masked(model, X, domain, uncertainty=False):
    points = np.atleast_2d(np.asarray(X, dtype=float))
    valid = domain.contains(points)
    mean = np.full(len(points), np.nan)
    std = np.full(len(points), np.nan)
    if valid.any():
        if uncertainty:
            pipeline = model.regressor_
            features = pipeline[:-1].transform(points[valid])
            prediction, sigma = pipeline[-1].predict(features, return_std=True)
            mean[valid] = model.transformer_.inverse_transform(
                prediction.reshape(-1, 1)
            ).ravel()
            std[valid] = sigma * model.transformer_.scale_[0]
        else:
            mean[valid] = model.predict(points[valid])
        invalid = (mean <= 0) | ~np.isfinite(mean)
        mean[invalid] = np.nan
        std[invalid] = np.nan
    return (mean, std) if uncertainty else mean


def best_rows(metrics):
    return metrics.sort_values(
        ['rmse_mm', 'mae_mm', 'approach', 'model']
    ).groupby('output', sort=False).head(1)
