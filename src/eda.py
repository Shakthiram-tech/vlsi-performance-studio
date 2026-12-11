"""EDA on training data only; keep the holdout separate from design decisions."""
import pandas as pd
import plotly.express as px
from src.config import *


def main():
    train = pd.read_csv(PROCESSED/'train.csv')
    REPORTS.mkdir(exist_ok=True)
    numeric = NUMERIC_FEATURES + TARGETS
    train[numeric].describe().T.to_csv(REPORTS/'descriptive_statistics.csv')
    corr = train[numeric].corr()
    corr.to_csv(REPORTS/'correlation.csv')
    train.Process_Corner.value_counts().to_csv(REPORTS/'corner_counts.csv')
    figs = [px.imshow(corr, zmin=-1, zmax=1, color_continuous_scale='RdBu_r', text_auto='.2f', title='Training data correlation'),
            px.histogram(train, x='Delay_ps', nbins=60, title='Training delay distribution'),
            px.histogram(train, x='Power_mW', nbins=50, title='Training power distribution'),
            px.scatter(train, x='Delay_ps', y='Power_mW', color='Process_Corner', title='Training power vs delay')]
    # One standalone HTML report, no network assets needed.
    parts = [f.to_html(full_html=False, include_plotlyjs=(i==0)) for i,f in enumerate(figs)]
    (REPORTS/'eda.html').write_text('<html><head><meta charset="utf-8"><title>Training EDA</title></head><body>'+''.join(parts)+'</body></html>', encoding='utf-8')
    print(train[numeric].describe().T.to_string())
    print('EDA saved to reports/eda.html')

if __name__ == '__main__':
    main()
