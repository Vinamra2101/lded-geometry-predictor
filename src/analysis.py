"""Exploratory attribution, explicitly separate from validation metrics."""

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from .models import SEED
from .preprocessing import INPUTS, TARGETS


def importance_table(model, df, output):
    result = permutation_importance(
        model, df[INPUTS].to_numpy(), df[TARGETS[output]].to_numpy(),
        scoring='neg_mean_absolute_error', n_repeats=20,
        random_state=SEED, n_jobs=1,
    )
    return pd.DataFrame({
        'input': INPUTS,
        'mae_increase_mm': result.importances_mean,
        'std_mm': result.importances_std,
    })


def shap_values(model, df, point):
    import shap

    background = df[INPUTS].to_numpy(float)
    explainer = shap.Explainer(
        model.predict, background, algorithm='exact', feature_names=INPUTS
    )
    explanation = explainer(np.asarray(point, float).reshape(1, 3))
    values = pd.DataFrame({
        'input': INPUTS, 'contribution_mm': explanation.values[0]
    })
    return values, float(explanation.base_values[0])
