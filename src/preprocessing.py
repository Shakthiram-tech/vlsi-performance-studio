"""Validate data, quarantine questionable records and split before fitting."""
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from src.config import *


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_preprocessor():
    # Fit this only inside the training pipeline, never on the full dataset.
    return ColumnTransformer([
        ('numeric', 'passthrough', NUMERIC_FEATURES),
        ('corner', OneHotEncoder(handle_unknown='error', sparse_output=False), CATEGORICAL_FEATURES),
    ], verbose_feature_names_out=False)


def clean_data(raw):
    required = FEATURES + TARGETS
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError(f'Missing required columns: {sorted(missing)}')
    data = raw[required].copy()
    data.insert(0, 'row_id', np.arange(len(data)))
    for col in NUMERIC_FEATURES + TARGETS:
        data[col] = pd.to_numeric(data[col], errors='coerce')
    data['Process_Corner'] = data['Process_Corner'].astype('string').str.strip().str.upper()
    checks = {
        'missing_or_nonfinite_numeric': ~np.isfinite(data[NUMERIC_FEATURES + TARGETS]).all(axis=1),
        'unknown_corner': ~data['Process_Corner'].isin(CORNERS),
        'nonpositive_delay': data['Delay_ps'] <= 0,
        'negative_power': data['Power_mW'] < 0,
        'nonpositive_geometry_or_voltage_or_load': (data[['Vdd_V','MOS_Width_um','MOS_Length_um','Load_Cap_fF']] <= 0).any(axis=1),
        'negative_threshold_voltage': data['Vth_V'] < 0,
        'invalid_fanout': (data.Fanout < 1) | (data.Fanout % 1 != 0),
        'duplicate_row': data.duplicated(subset=required, keep='first'),
    }
    flags = pd.DataFrame(checks).fillna(False)
    invalid = flags.any(axis=1)
    rejected = data.loc[invalid].copy()
    rejected['reason'] = flags.loc[invalid].apply(lambda r: '; '.join(r.index[r]), axis=1)
    clean = data.loc[~invalid].copy()
    clean['Fanout'] = clean['Fanout'].astype(int)
    quality = {'raw_rows': len(raw), 'raw_columns': len(raw.columns),
               'raw_missing_cells': int(raw.isna().sum().sum()),
               'raw_duplicate_rows': int(raw.duplicated().sum()),
               'flag_counts': {k: int(v) for k,v in flags.sum().items()},
               'rejected_rows': len(rejected), 'clean_rows': len(clean),
               'policy': 'Quarantine nonpositive delay as inconsistent with ordinary positive propagation delay; source cause unverified. Retain positive outliers. No score-based removal.'}
    return clean, rejected, quality


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    clean, rejected, quality = clean_data(pd.read_csv(RAW))
    # Random split as specified by the PPT. Related configurations may need grouped validation.
    train, test = train_test_split(clean, test_size=TEST_SIZE, random_state=SEED)
    train.to_csv(PROCESSED/'train.csv', index=False)
    test.to_csv(PROCESSED/'test.csv', index=False)
    rejected.to_csv(PROCESSED/'rejected_rows.csv', index=False)
    quality.update(train_rows=len(train), test_rows=len(test), seed=SEED,
                   raw_sha256=digest(RAW), train_sha256=digest(PROCESSED/'train.csv'),
                   test_sha256=digest(PROCESSED/'test.csv'))
    (REPORTS/'data_quality.json').write_text(json.dumps(quality, indent=2))
    print(json.dumps(quality, indent=2))

if __name__ == '__main__':
    main()
