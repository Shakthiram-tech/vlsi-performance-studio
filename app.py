"""Streamlit entry point. Run only after preprocessing, training and evaluation."""
import json
import pandas as pd
import streamlit as st
from src.config import RAW, PROCESSED, REPORTS, MODELS, MODEL_PATH
from src.predict import load_bundle
from src.preprocessing import digest
from dashboard import views

st.set_page_config(page_title='VLSI Performance Studio', layout='wide')
st.title('VLSI Performance Studio')
st.caption('ML-based circuit performance estimator | Early-stage design exploration')

@st.cache_resource
def cached_model(model_hash, metadata_hash):
    return load_bundle()

@st.cache_data
def cached_csv(path, fingerprint):
    return pd.read_csv(path)

try:
    quality = json.loads((REPORTS/'data_quality.json').read_text())
    evaluation = json.loads((REPORTS/'evaluation_metadata.json').read_text())
    model, meta = cached_model(digest(MODEL_PATH), digest(MODELS/'metadata.json'))
    if (meta['raw_sha256'] != digest(RAW) or meta['train_sha256'] != digest(PROCESSED/'train.csv')
        or meta['test_sha256'] != digest(PROCESSED/'test.csv') or meta['model_sha256'] != evaluation['model_sha256']
        or meta['test_sha256'] != evaluation['test_sha256'] or quality['raw_sha256'] != meta['raw_sha256']
        or quality['train_sha256'] != meta['train_sha256'] or quality['test_sha256'] != meta['test_sha256']):
        raise ValueError('Artifacts are stale. Re-run the offline pipeline.')
    for name, expected in evaluation['report_hashes'].items():
        if digest(REPORTS/name) != expected:
            raise ValueError(f'Stale report: {name}. Run evaluation again.')
    train = cached_csv(str(PROCESSED/'train.csv'),meta['train_sha256'])
    metrics = cached_csv(str(REPORTS/'metrics.csv'),evaluation['report_hashes']['metrics.csv'])
    predictions = cached_csv(str(REPORTS/'predictions.csv'),evaluation['report_hashes']['predictions.csv'])
    importance = cached_csv(str(REPORTS/'feature_importance.csv'),evaluation['report_hashes']['feature_importance.csv'])
except (OSError, ValueError, KeyError) as exc:
    st.error(f'Cannot load model or reports: {exc}')
    st.code('python -m src.preprocessing\npython -m src.train\npython -m src.evaluate')
    st.stop()

if 'history' not in st.session_state:
    st.session_state.history = []
inputs = views.inputs_sidebar(meta)
page = st.sidebar.radio('Module', ['Overview','Circuit Predictor','What-if Analysis','Design Comparison','Session History','Analytics & Explorer','Model Insights'])
if page == 'Overview':
    views.overview(meta,quality,metrics)
elif page == 'Circuit Predictor':
    views.predictor(model,meta,inputs)
elif page == 'What-if Analysis':
    views.what_if(model,meta,inputs)
elif page == 'Design Comparison':
    views.comparison()
elif page == 'Session History':
    views.session_history()
elif page == 'Analytics & Explorer':
    views.analytics(train)
else:
    views.model_insights(metrics,predictions,importance)
