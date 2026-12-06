import importlib.metadata
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneOut

from .models import MODEL_NAMES, SEED, make_model
from .preprocessing import (
    INPUTS, PROCESS_APPROACH, ROOT, TARGETS, data_hash, load_dataset,
)


def score(reference, predicted):
    return {
        'r2': r2_score(reference, predicted),
        'mae_mm': mean_absolute_error(reference, predicted),
        'rmse_mm': float(np.sqrt(mean_squared_error(reference, predicted))),
    }


def rank_models(metrics):
    ranked = metrics.sort_values(
        ['output', 'rmse_mm', 'mae_mm', 'approach', 'model']
    ).copy()
    ranked['rank'] = ranked.groupby('output').cumcount() + 1
    return ranked


def evaluate(df, progress=None):
    inputs = df[INPUTS].to_numpy(float)
    metrics, predictions = [], []
    fitted = {}
    for approach in (PROCESS_APPROACH,):
        for output, target in TARGETS.items():
            reference = df[target].to_numpy(float)
            for name in MODEL_NAMES:
                estimator = make_model(name, approach, output)
                predicted = np.empty(len(reference))
                splits = LeaveOneOut().split(inputs)
                for train_indices, test_indices in splits:
                    fold = clone(estimator).fit(
                        inputs[train_indices], reference[train_indices]
                    )
                    predicted[test_indices] = fold.predict(
                        inputs[test_indices]
                    )
                metrics.append(dict(
                    approach=approach, output=output, model=name,
                    **score(reference, predicted),
                ))
                for index in range(len(reference)):
                    predictions.append(dict(
                        approach=approach, output=output, model=name,
                        original_row=int(df.original_row.iloc[index]),
                        reference_mm=reference[index],
                        predicted_mm=predicted[index],
                        residual_mm=reference[index] - predicted[index],
                    ))
                fitted[(approach, output, name)] = estimator.fit(
                    inputs, reference
                )
                if progress:
                    progress(f'{approach} / {output} / {name}')
    return (
        rank_models(pd.DataFrame(metrics)), pd.DataFrame(predictions), fitted
    )


def save_results(metrics, predictions, output_dir=ROOT / 'results'):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / 'model_metrics.csv', index=False)
    predictions.to_csv(output_dir / 'predictions.csv', index=False)
    metadata = {
        'data_sha256': data_hash(),
        'seed': SEED,
        'observations': len(load_dataset()),
        'validation': (
            'LeaveOneOut; pooled out-of-fold metrics; no hyperparameter tuning'
        ),
        'selection': (
            'minimum LOOCV RMSE across six process-parameter models per output; '
            'tie-break MAE, approach, name'
        ),
        'python': platform.python_version(),
        'packages': {
            package: importlib.metadata.version(package)
            for package in [
                'numpy', 'pandas', 'scikit-learn',
                'xgboost', 'streamlit', 'plotly',
            ]
        },
    }
    (output_dir / 'run_metadata.json').write_text(
        json.dumps(metadata, indent=2) + '\n'
    )


def load_results(output_dir=ROOT / 'results'):
    """Use the archived held-out results consistently across platforms."""
    output_dir = Path(output_dir)
    metadata = json.loads((output_dir / 'run_metadata.json').read_text())
    if metadata['data_sha256'] != data_hash():
        raise ValueError('Saved evaluation does not match the dataset.')
    metrics = pd.read_csv(output_dir / 'model_metrics.csv')
    predictions = pd.read_csv(output_dir / 'predictions.csv')
    if (set(metrics.approach) != {PROCESS_APPROACH}
            or set(predictions.approach) != {PROCESS_APPROACH}):
        raise ValueError('Saved evaluation must use process parameters only.')
    return metrics, predictions
