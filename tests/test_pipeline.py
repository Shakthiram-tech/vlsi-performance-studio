import json
import numpy as np
import pandas as pd
import pytest
from src.config import *
from src.preprocessing import clean_data, build_preprocessor, digest
from src.train import build_model
from src.predict import load_bundle, predict
from src.evaluate import calculate_metrics


def test_dataset_cleaning():
    clean, rejected, quality = clean_data(pd.read_csv(RAW))
    assert (len(clean), len(rejected)) == (1991,9)
    assert (clean.Delay_ps>0).all()
    assert rejected.reason.str.contains('nonpositive_delay').all()
    assert quality['raw_missing_cells']==0


def test_split_and_encoding():
    tr,te = [pd.read_csv(PROCESSED/f'{s}.csv') for s in ('train','test')]
    assert (len(tr),len(te)) == (1592,399)
    assert set(tr.row_id).isdisjoint(te.row_id)
    prep = build_preprocessor().fit(tr[FEATURES])
    x = prep.transform(te[FEATURES])
    assert x.shape == (399,10)
    assert np.allclose(x[:,-3:].sum(axis=1),1)


def test_saved_model_and_pdp():
    model,meta = load_bundle()
    row = pd.read_csv(PROCESSED/'train.csv').iloc[0][FEATURES].to_dict()
    result = predict(model,meta,row)
    assert model.named_steps['regressor'].regressor_.n_estimators == 100
    assert (result[TARGETS]>0).all().all()
    assert np.allclose(result.PDP_fJ,result.Delay_ps*result.Power_mW)


def test_input_validation():
    model,meta = load_bundle()
    row = pd.read_csv(PROCESSED/'train.csv').iloc[0][FEATURES].to_dict()
    with pytest.raises(ValueError):
        predict(model,meta,{**row,'Vdd_V': 99})
    with pytest.raises(ValueError):
        predict(model,meta,{**row,'Process_Corner':'UNKNOWN'})
    with pytest.raises(ValueError):
        predict(model,meta,{**row,'Fanout': 1.5})


def test_evaluation_reproducible():
    model,meta = load_bundle()
    data = pd.read_csv(PROCESSED/'test.csv')
    expected = pd.read_csv(REPORTS/'metrics.csv').query("model=='scaled_random_forest' and split=='test'")
    scores = calculate_metrics(data[TARGETS],model.predict(data[FEATURES]))
    assert np.allclose(scores[['R2','MAE','MSE','RMSE']],expected[['R2','MAE','MSE','RMSE']])
    assert meta['test_sha256']==digest(PROCESSED/'test.csv')
