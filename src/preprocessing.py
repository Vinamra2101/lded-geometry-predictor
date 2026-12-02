"""Strict schema checks; the source table is never cleaned or overwritten."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / 'data' / 'dataset.csv'
INPUTS = ['power_W', 'speed_mm_min', 'feed_g_min']
TARGETS = {'Height': 'height_synthetic_mm', 'Width': 'width_synthetic_mm',
           'Penetration': 'depth_synthetic_mm'}
LABELS = {'power_W': 'Laser power (W)', 'speed_mm_min': 'Scanning speed (mm/min)',
          'feed_g_min': 'Powder feed rate (g/min)'}


def load_dataset(path=DATA_PATH):
    df = pd.read_csv(path)
    required = INPUTS + list(TARGETS.values()) + ['original_row', 'provenance', 'speed_mm_s', 'feed_mg_s']
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    values = df[INPUTS + list(TARGETS.values())].to_numpy(float)
    if len(df) < 8 or not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError('At least eight rows with finite, positive inputs and outputs are required.')
    if df[INPUTS].duplicated().any() or df.original_row.duplicated().any():
        raise ValueError('Duplicate design points or source row identifiers require explicit review.')
    if not np.allclose(df.speed_mm_min, df.speed_mm_s * 60, rtol=0, atol=1e-9):
        raise ValueError('Scanning speed conversion is inconsistent.')
    if not np.allclose(df.feed_g_min, df.feed_mg_s * 0.06, rtol=0, atol=1e-9):
        raise ValueError('Powder feed conversion is inconsistent.')
    return df


def data_hash(path=DATA_PATH):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
