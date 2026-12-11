"""Seven presentation-aligned dashboard views. No model fitting in this module."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.config import FEATURES, NUMERIC_FEATURES, TARGETS, LABELS
from src.predict import predict


def csv_download(data, name, key):
    st.download_button('Download CSV', data.to_csv(index=False).encode(), name, 'text/csv', key=key)


def show_metrics(row):
    cols = st.columns(3)
    cols[0].metric('Estimated delay', f'{row.Delay_ps:.3f} ps')
    cols[1].metric('Estimated power', f'{row.Power_mW:.6f} mW')
    cols[2].metric('Estimated PDP', f'{row.PDP_fJ:.4f} fJ')


def overview(meta, quality, metrics):
    st.header('Overview')
    a,b,c,d = st.columns(4)
    a.metric('Raw records', quality['raw_rows'])
    b.metric('Quarantined', quality['rejected_rows'])
    c.metric('Training records', quality['train_rows'])
    d.metric('Test records', quality['test_rows'])
    st.markdown('**Pipeline:** CSV → validation → 80:20 split → one-hot encoding → 100-tree multi-output Random Forest → predictions → PDP.')
    st.write('Seven numerical features and one categorical feature. Input scaling is unnecessary; the two targets are standardized during training and restored to original units at prediction time.')
    st.dataframe(metrics.query("model == 'scaled_random_forest' and split == 'test'")[[ 'target','R2','MAE','MSE','RMSE']], hide_index=True)
    st.info('Estimates for early design exploration only. Dataset origin, SPICE agreement and physical safety have not been independently verified. The model is not a circuit simulator.')
    st.caption(quality['policy'])


def inputs_sidebar(meta):
    st.sidebar.header('Circuit parameters')
    values = {}
    for feature in NUMERIC_FEATURES:
        b = meta['bounds'][feature]
        lo, hi, mid = b['min'], b['max'], b['median']
        if lo == hi:
            values[feature] = int(lo) if feature == 'Fanout' else lo
            st.sidebar.write(f'{LABELS[feature]}: {lo}')
        elif feature == 'Fanout':
            values[feature] = st.sidebar.slider(LABELS[feature], int(lo), int(hi), int(round(mid)), key=feature)
        else:
            values[feature] = st.sidebar.slider(LABELS[feature], float(lo), float(hi), float(mid), step=float((hi-lo)/200), format='%.6f', key=feature)
    values['Process_Corner'] = st.sidebar.selectbox('Manufacturing process corner', meta['corners'])
    st.sidebar.caption('Ranges reflect training observations, not certified design limits. Combinations inside individual ranges may still be unfamiliar to the model.')
    return values


def predictor(model, meta, inputs):
    st.header('Circuit Predictor')
    result = predict(model, meta, inputs)
    row = result.iloc[0]
    show_metrics(row)
    st.caption('PDP (fJ) = predicted power (mW) × predicted delay (ps). PDP is derived, not a third trained target.')
    flags = []
    if row.Power_mW > meta['reference_power_p90']:
        flags.append('Predicted power exceeds the training-set 90th percentile.')
    if row.Delay_ps > meta['reference_delay_p85']:
        flags.append('Predicted delay exceeds the training-set 85th percentile.')
    if flags:
        st.warning(' '.join(flags))
    else:
        st.info('Neither statistical screening threshold is exceeded.')
    st.caption('Percentiles are descriptive screening references, not physical safety or timing specifications.')
    st.dataframe(result, hide_index=True)
    a,b = st.columns(2)
    with a:
        if st.button('Save design to session', key='save_design'):
            counter = st.session_state.get('next_design_id',1)
            st.session_state.history.append({'Design': f'Design {counter}', **row.to_dict()})
            st.session_state.next_design_id = counter + 1
            st.success('Design saved.')
    with b:
        csv_download(result, 'prediction.csv', 'predict_download')


def what_if(model, meta, inputs):
    st.header('What-if Analysis')
    feature = st.selectbox('Parameter to vary', NUMERIC_FEATURES, format_func=lambda x: LABELS[x])
    overlay = st.checkbox('Compare all process corners', value=True)
    b = meta['bounds'][feature]
    values = np.arange(int(b['min']),int(b['max'])+1) if feature=='Fanout' else np.linspace(b['min'],b['max'],60)
    corners = meta['corners'] if overlay else [inputs['Process_Corner']]
    designs = [{**inputs, feature: float(x), 'Process_Corner': corner} for corner in corners for x in values]
    data = predict(model,meta,pd.DataFrame(designs))
    for target in TARGETS+['PDP_fJ']:
        st.plotly_chart(px.line(data,x=feature,y=target,color='Process_Corner', labels=LABELS, title=f'Predicted {LABELS[target]}'),use_container_width=True)
    st.caption('Model sensitivity with other inputs held fixed; not proof of a causal physical relationship.')
    csv_download(data,'sensitivity.csv','sweep_download')


def pareto_flags(data):
    """True when no other saved design is no worse in both and better in one."""
    vals = data[['Power_mW','Delay_ps']].to_numpy()
    return [not bool(((vals <= v).all(axis=1) & (vals < v).any(axis=1)).any()) for v in vals]


def comparison():
    st.header('Design Comparison')
    history = pd.DataFrame(st.session_state.history)
    if len(history)<2:
        st.info('Save at least two designs in Circuit Predictor to compare them.')
        return
    selected = st.multiselect('Designs to compare', history.Design.tolist(), default=history.Design.tolist())
    if len(selected)<2:
        st.info('Select at least two designs.')
        return
    data = history[history.Design.isin(selected)].copy()
    baseline = st.selectbox('Reference design', selected)
    ref = data.loc[data.Design == baseline].iloc[0]
    for t in TARGETS+['PDP_fJ']:
        data[f'Delta_{t}'] = data[t]-ref[t]
    data['Pareto efficient (selected designs)'] = pareto_flags(data)
    st.dataframe(data,hide_index=True)
    for t in TARGETS+['PDP_fJ']:
        st.plotly_chart(px.bar(data,x='Design',y=t,labels=LABELS,title=LABELS[t]),use_container_width=True)
    st.plotly_chart(px.scatter(data,x='Delay_ps',y='Power_mW',color='Pareto efficient (selected designs)',hover_name='Design',labels=LABELS,title='Predicted power-delay Pareto screening'),use_container_width=True)
    st.caption('Pareto-efficient means non-dominated among the selected designs, not globally optimal. Verify candidates with a simulator.')
    csv_download(data,'design_comparison.csv','compare_download')


def session_history():
    st.header('Session History')
    data = pd.DataFrame(st.session_state.history)
    if data.empty:
        st.info('No saved predictions yet.')
        return
    st.dataframe(data,hide_index=True)
    csv_download(data,'prediction_history.csv','history_download')
    if st.button('Clear saved designs',key='clear_history'):
        st.session_state.history = []
        st.rerun()
    st.caption('Only designs explicitly saved in Circuit Predictor are recorded. History is session-local; export CSV to keep it.')


def analytics(train):
    st.header('Analytics & Dataset Explorer')
    st.caption('Training data only; observed dataset values, not model estimates.')
    selected = st.multiselect('Filter process corners', sorted(train.Process_Corner.unique()), default=sorted(train.Process_Corner.unique()))
    data = train[train.Process_Corner.isin(selected)].copy()
    if data.empty:
        st.info('Select at least one process corner.')
        return
    st.dataframe(data,hide_index=True)
    csv_download(data,'filtered_training_data.csv','data_download')
    st.dataframe(data[NUMERIC_FEATURES+TARGETS].describe().T)
    for target in TARGETS:
        st.plotly_chart(px.histogram(data,x=target,color='Process_Corner',labels=LABELS),use_container_width=True)
        st.plotly_chart(px.box(data,x='Process_Corner',y=target,labels=LABELS),use_container_width=True)
    st.plotly_chart(px.scatter(data,x='Delay_ps',y='Power_mW',color='Process_Corner',labels=LABELS),use_container_width=True)
    st.plotly_chart(px.imshow(data[NUMERIC_FEATURES+TARGETS].corr(),zmin=-1,zmax=1,color_continuous_scale='RdBu_r',text_auto='.2f'),use_container_width=True)


def model_insights(metrics, predictions, importance):
    st.header('Model Insights')
    st.write('Held-out metrics per target (original units); training scores are included to reveal generalization gaps.')
    st.dataframe(metrics,hide_index=True)
    test = metrics.query("split == 'test'")
    st.plotly_chart(px.bar(test,x='target',y='R2',color='model',barmode='group',title='Held-out R² comparison'),use_container_width=True)
    for target in TARGETS:
        x,y = f'actual_{target}', f'predicted_{target}'
        lo = min(predictions[x].min(),predictions[y].min())
        hi = max(predictions[x].max(),predictions[y].max())
        fig = px.scatter(predictions,x=x,y=y,hover_data=['row_id'],title=f'Parity plot: {LABELS[target]}')
        fig.add_trace(go.Scatter(x=[lo,hi],y=[lo,hi],mode='lines',name='Perfect prediction',line=dict(dash='dash')))
        st.plotly_chart(fig,use_container_width=True)
        errors = predictions.assign(residual=predictions[x]-predictions[y])
        fig = px.scatter(errors,x=y,y='residual',title=f'Residuals: {LABELS[target]}')
        fig.add_hline(y=0,line_dash='dash')
        st.plotly_chart(fig,use_container_width=True)
    st.plotly_chart(px.bar(importance.sort_values('importance'),x='importance',y='feature',orientation='h',title='Combined forest feature importance'),use_container_width=True)
    st.caption('Impurity-based importance reflects the fitted model, not causal influence. One-hot categories appear individually. The held-out scores are not proof of silicon-level accuracy.')
    csv_download(metrics,'metrics.csv','metrics_download')
