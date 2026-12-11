"""Reusable inference interface, independent of Streamlit."""
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
from src.config import *
from src.preprocessing import digest


def load_bundle():
    meta = json.loads((MODELS/'metadata.json').read_text())
    if sklearn.__version__ != meta['sklearn_version']:
        raise ValueError('Scikit-learn version differs from training. Install pinned requirements or retrain.')
    if digest(MODEL_PATH) != meta['model_sha256']:
        raise ValueError('Model and metadata do not match. Retrain.')
    # Joblib/pickle must only be loaded from trusted, locally generated artifacts.
    return joblib.load(MODEL_PATH), meta


def predict(model, meta, inputs):
    frame = pd.DataFrame([inputs] if isinstance(inputs,dict) else inputs).copy()
    missing = set(FEATURES) - set(frame.columns)
    if missing or frame.empty:
        raise ValueError(f'Missing features or empty input: {sorted(missing)}')
    frame = frame[FEATURES]
    for col in NUMERIC_FEATURES:
        frame[col] = pd.to_numeric(frame[col],errors='raise')
        b = meta['bounds'][col]
        if not np.isfinite(frame[col]).all() or not frame[col].between(b['min'], b['max']).all():
            raise ValueError(f'{col} is outside training bounds [{b["min"]}, {b["max"]}].')
    if (frame.Fanout % 1 != 0).any():
        raise ValueError('Fanout must be an integer.')
    if not frame.Process_Corner.isin(meta['corners']).all():
        raise ValueError('Unknown process corner.')
    preds = model.predict(frame)
    out = frame.copy()
    out[TARGETS] = preds
    out['PDP_fJ'] = out.Delay_ps * out.Power_mW
    return out
