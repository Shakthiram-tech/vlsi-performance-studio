"""Fit 100-tree multi-output Random Forests and a mean baseline on training data."""
import json
import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyRegressor
from src.config import *
from src.preprocessing import build_preprocessor, digest


def build_model(scale_targets=True):
    forest = RandomForestRegressor(n_estimators=N_ESTIMATORS, random_state=SEED, n_jobs=-1)
    # Target scaling balances the two outputs in the shared tree splitting objective.
    estimator = TransformedTargetRegressor(regressor=forest, transformer=StandardScaler()) if scale_targets else forest
    return Pipeline([('preprocess', build_preprocessor()), ('regressor', estimator)])


def main():
    quality = json.loads((REPORTS/'data_quality.json').read_text())
    if quality['raw_sha256'] != digest(RAW) or quality['train_sha256'] != digest(PROCESSED/'train.csv') or quality['test_sha256'] != digest(PROCESSED/'test.csv'):
        raise ValueError('Dataset/split changed. Run preprocessing again.')
    train = pd.read_csv(PROCESSED/'train.csv')
    X_train, y_train = train[FEATURES], train[TARGETS]
    MODELS.mkdir(exist_ok=True)
    models = {'scaled_random_forest': build_model(),
              'unscaled_random_forest': build_model(False),
              'mean_baseline': DummyRegressor(strategy='mean')}
    for name, model in models.items():
        model.fit(X_train, y_train)
        if name == 'scaled_random_forest':
            path = MODEL_PATH
        else:
            path = MODELS / f'{name}.joblib'
        joblib.dump(model, path, compress=3)
        print(f'Trained and saved: {path.name}')
    # Explicitly chosen before inspecting the test scores; no test-based model selection.
    bounds = {c: {'min': float(train[c].min()), 'max': float(train[c].max()),
                  'median': float(train[c].median())} for c in NUMERIC_FEATURES}
    meta = {'model': 'scaled_random_forest', 'n_estimators': N_ESTIMATORS,
            'sklearn_version': sklearn.__version__, 'features': FEATURES, 'targets': TARGETS,
            'bounds': bounds, 'corners': sorted(train.Process_Corner.unique().tolist()),
            'train_sha256': quality['train_sha256'], 'test_sha256': quality['test_sha256'],
            'raw_sha256': quality['raw_sha256'], 'model_sha256': digest(MODEL_PATH),
            'model_hashes': {name: digest(MODEL_PATH if name == 'scaled_random_forest' else MODELS/f'{name}.joblib') for name in models},
            'reference_power_p90': float(train.Power_mW.quantile(.90)),
            'reference_delay_p85': float(train.Delay_ps.quantile(.85))}
    (MODELS/'metadata.json').write_text(json.dumps(meta, indent=2))

if __name__ == '__main__':
    main()
