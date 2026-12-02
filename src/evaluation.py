"""Pooled out-of-fold metrics; each held-out row is predicted exactly once."""
from pathlib import Path
import json
import platform
import importlib.metadata
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import LeaveOneOut
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from .models import MODEL_NAMES, make_model, SEED
from .preprocessing import INPUTS, TARGETS, ROOT, load_dataset, data_hash


def score(y, p):
    return {'r2': r2_score(y, p), 'mae_mm': mean_absolute_error(y, p),
            'rmse_mm': float(np.sqrt(mean_squared_error(y, p)))}


def rank_models(metrics):
    ranked = metrics.sort_values(['output', 'rmse_mm', 'mae_mm', 'approach', 'model']).copy()
    ranked['rank'] = ranked.groupby('output').cumcount() + 1
    return ranked


def evaluate(df, progress=None):
    X = df[INPUTS].to_numpy(float)
    metrics, predictions = [], []
    fitted = {}
    for approach in ('A', 'B'):
        for output, target in TARGETS.items():
            y = df[target].to_numpy(float)
            for name in MODEL_NAMES:
                estimator = make_model(name, approach, output)
                pred = np.empty(len(y))
                for train, test in LeaveOneOut().split(X):
                    fold = clone(estimator).fit(X[train], y[train])
                    pred[test] = fold.predict(X[test])
                metrics.append(dict(approach=approach, output=output, model=name, **score(y, pred)))
                for i in range(len(y)):
                    predictions.append(dict(approach=approach, output=output, model=name,
                        original_row=int(df.original_row.iloc[i]), reference_mm=y[i],
                        predicted_mm=pred[i], residual_mm=y[i]-pred[i]))
                fitted[(approach, output, name)] = estimator.fit(X, y)
                if progress:
                    progress(f'{approach} / {output} / {name}')
    return rank_models(pd.DataFrame(metrics)), pd.DataFrame(predictions), fitted


def save_results(metrics, predictions, output_dir=ROOT / 'results'):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / 'model_metrics.csv', index=False)
    predictions.to_csv(output_dir / 'predictions.csv', index=False)
    metadata = {'data_sha256': data_hash(), 'seed': SEED, 'observations': len(load_dataset()),
        'validation': 'LeaveOneOut; pooled out-of-fold metrics; no hyperparameter tuning',
        'selection': 'minimum LOOCV RMSE across 12 candidates per output; tie-break MAE, approach, name',
        'python': platform.python_version(),
        'packages': {p: importlib.metadata.version(p) for p in
                     ['numpy', 'pandas', 'scikit-learn', 'xgboost', 'streamlit', 'plotly']}}
    (output_dir / 'run_metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
