"""Evaluate fixed models on train and held-out test sets; no fitting here."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from src.config import *
from src.preprocessing import digest


def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred, multioutput='raw_values')
    return pd.DataFrame({'target': TARGETS,
                         'R2': r2_score(y_true, y_pred, multioutput='raw_values'),
                         'MAE': mean_absolute_error(y_true, y_pred, multioutput='raw_values'),
                         'MSE': mse, 'RMSE': np.sqrt(mse)})


def main():
    meta = json.loads((MODELS/'metadata.json').read_text())
    if any(meta[f'{s}_sha256'] != digest(PROCESSED/f'{s}.csv') for s in ('train','test')) or meta['raw_sha256'] != digest(RAW):
        raise ValueError('Split or raw data changed. Reprocess and retrain.')
    train, test = [pd.read_csv(PROCESSED/f'{s}.csv') for s in ('train','test')]
    assert set(train.row_id).isdisjoint(test.row_id)
    paths = {'scaled_random_forest': MODEL_PATH,
             'unscaled_random_forest': MODELS/'unscaled_random_forest.joblib',
             'mean_baseline': MODELS/'mean_baseline.joblib'}
    frames = []
    for name,path in paths.items():
        if digest(path) != meta['model_hashes'][name]:
            raise ValueError(f'Model changed: {path}. Retrain before evaluation.')
        model = joblib.load(path)
        for split, data in [('train',train), ('test',test)]:
            preds = model.predict(data[FEATURES])
            metrics = calculate_metrics(data[TARGETS], preds)
            metrics.insert(0,'split',split)
            metrics.insert(0,'model',name)
            frames.append(metrics)
            if name == 'scaled_random_forest' and split == 'test':
                out = data[['row_id']+FEATURES].copy()
                for i,t in enumerate(TARGETS):
                    out[f'actual_{t}'] = data[t].to_numpy()
                    out[f'predicted_{t}'] = preds[:,i]
                out['actual_PDP_fJ'] = data.Delay_ps * data.Power_mW
                out['predicted_PDP_fJ'] = preds[:,0]*preds[:,1]
                out.to_csv(REPORTS/'predictions.csv',index=False)
        if name == 'scaled_random_forest':
            prep = model.named_steps['preprocess']
            forest = model.named_steps['regressor'].regressor_
            imp = pd.DataFrame({'feature': prep.get_feature_names_out(), 'importance': forest.feature_importances_})
            imp.sort_values('importance',ascending=False).to_csv(REPORTS/'feature_importance.csv',index=False)
    result = pd.concat(frames,ignore_index=True)
    result.to_csv(REPORTS/'metrics.csv',index=False)
    (REPORTS/'evaluation_metadata.json').write_text(json.dumps({'model_sha256': meta['model_sha256'], 'test_sha256': meta['test_sha256'], 'report_hashes': {n: digest(REPORTS/n) for n in ('metrics.csv','predictions.csv','feature_importance.csv')}},indent=2))
    print(result.to_string(index=False))

if __name__ == '__main__':
    main()
