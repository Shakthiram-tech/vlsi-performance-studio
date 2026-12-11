from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/vlsi_circuit_parameter_dataset.csv'
PROCESSED = ROOT / 'data/processed'
REPORTS = ROOT / 'reports'
MODELS = ROOT / 'models'
MODEL_PATH = MODELS / 'random_forest.joblib'
NUMERIC_FEATURES = ['Vdd_V', 'Temperature_C', 'MOS_Width_um', 'MOS_Length_um',
                    'Vth_V', 'Load_Cap_fF', 'Fanout']
CATEGORICAL_FEATURES = ['Process_Corner']
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGETS = ['Delay_ps', 'Power_mW']
CORNERS = ['FF', 'SS', 'TT']
SEED = 42
TEST_SIZE = 0.2
N_ESTIMATORS = 100
LABELS = {'Vdd_V': 'Supply voltage (V)', 'Temperature_C': 'Temperature (°C)',
          'MOS_Width_um': 'MOS width (µm)', 'MOS_Length_um': 'MOS length (µm)',
          'Vth_V': 'Threshold voltage (V)', 'Load_Cap_fF': 'Load capacitance (fF)',
          'Fanout': 'Fanout', 'Process_Corner': 'Process corner',
          'Delay_ps': 'Delay (ps)', 'Power_mW': 'Power (mW)', 'PDP_fJ': 'PDP (fJ)'}
