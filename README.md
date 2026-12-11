# VLSI Performance Studio

An educational ISMLA project for estimating propagation delay and power from eight circuit parameters using a multi-output Random Forest. The dashboard derives PDP and supports rapid exploratory screening. It is not a SPICE simulator or hardware safety certification system.

## Run on Windows / VS Code

Open this directory (the one containing `app.py`) as your VS Code workspace. Use Python 3.11 or 3.12. From its terminal:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If using `uv` instead:

```powershell
uv venv --python 3.11
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
```

If PowerShell blocks activation, use the interpreter directly (e.g. `\.venv\Scripts\python.exe` with a leading dot for the current directory: `.\.venv\Scripts\python.exe -m pip install -r requirements.txt`), or use the Command Prompt terminal and `.venv\Scripts\activate.bat`.

Run the following commands one at a time, from the project root:

```powershell
python -m src.preprocessing
python -m src.eda
python -m src.train
python -m src.evaluate
python -m pytest -q
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally `http://localhost:8501`). The EDA report `reports/eda.html` can also be opened in any browser. The ZIP includes outputs generated from your original CSV, but running the pipeline on your machine is recommended for learning and verifying version compatibility. Never load a Joblib file from an untrusted source. The dashboard does not retrain the model. Re-run preprocessing, EDA, training and evaluation whenever the data or model changes. The dashboard checks artifact hashes to catch stale outputs.

## Source files

| File | Responsibility |
|---|---|
| `src/config.py` | Paths, schema, target order, seed, number of trees, display labels |
| `src/preprocessing.py` | Validate input schema and rows, record rejected rows, make reproducible 80/20 split; preprocessing factory |
| `src/eda.py` | Training-only EDA, statistical summary, correlation and HTML charts |
| `src/train.py` | Define pipeline and fit three estimators on training records only; save Joblib models and training bounds |
| `src/evaluate.py` | Evaluate fixed models on train/test separately, calculate R², MAE, MSE, RMSE per target; save parity data, PDP and feature importance |
| `src/predict.py` | Load the persisted model and enforce training-data bounds; produce both targets and derived PDP |
| `dashboard/views.py` | Seven user-facing modules; charts, filtering, session history, comparison |
| `app.py` | Streamlit entry point, caching and page routing |
| `tests/test_pipeline.py` | Automated checks for data cleaning, split, encoding, inference, input guards and reproducible metrics |

## ML workflow

1. Original CSV preserved in `data/raw/`. Nine nonpositive-delay rows are quarantined (not overwritten or silently clipped); their origin is unknown. The ordinary positive-delay interpretation is an explicit assumption. No positive outliers are removed.
2. 1,991 usable records → 1,592 training, 399 test records (`random_state=42`, test fraction 0.20). The split changes relative to the original 2,000-row run, so do not directly attribute score changes to encoding or scaling alone.
3. A `ColumnTransformer` passes through seven numerical input features and one-hot encodes `Process_Corner` into three binary columns, producing ten model input columns. Both the preprocessor and target scaler are fitted on the training set only.
4. `RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)` learns both targets simultaneously. The main model uses `TransformedTargetRegressor` with `StandardScaler` on **y**, not X. Target standardization makes the split criterion less dominated by the numerical units of delay. Predictions are inverse-transformed automatically.
5. Fit a second forest without target scaling and a mean baseline for comparison. The main model is chosen by design (balanced target scales), not by maximizing the test-set score. Test scores are diagnostic and should not be repeatedly tuned against. Future model selection should use training-only cross-validation and independent final validation.
6. Evaluate per target in original units. Calculate PDP = power (mW) × delay (ps) in fJ, not a separately trained target. R² is not percentage accuracy; MSE has squared target units.
7. Persist models and reports. Use bounded inputs, charts, per-corner what-if sweeps, comparisons and session-local saved predictions. The training-data percentiles are statistical flags, not safety limits.

## Reproduced metrics (scikit-learn 1.8.0)

| Model | Test Delay R² | Test Power R² |
|---|---:|---:|
| Mean baseline | -0.000159 | -0.000994 |
| Unscaled 100-tree forest | 0.761588 | 0.410890 |
| Target-scaled 100-tree forest | 0.742322 | 0.461440 |

| Main model | Delay | Power |
|---|---:|---:|
| Test MAE | 18.919789 ps | 0.004320517 mW |
| Test MSE | 2953.035406 ps² | 0.0000369485 mW² |
| Test RMSE | 54.341838 ps | 0.006078532 mW |

Training R²: delay 0.972983, power 0.920747. The generalization gap is not resolved. Scaling improves power but trades away some delay accuracy on this split. No hyperparameter search or independent SPICE validation is claimed.

## PPT alignment

The seven modules are Overview, Circuit Predictor, What-if Analysis, Design Comparison, Session History, Analytics & Explorer, and Model Insights. Design comparison supports deltas and Pareto screening among saved predictions, not automated global optimization. Session history stores explicitly saved designs. Feature importance is combined impurity-based importance, not causal or per-target importance. The dashboard includes parity and residual plots and CSV exports.

Update the PPT to state 2,000 raw records, 9 quarantined, 1,991 retained, 1,592 training, 399 test; 100 trees; one-hot encoding; target scaling; and actual separate evaluation scores. The source CSV does not verify that the data came from SPICE, nor do these scripts benchmark inference latency or validate physical accuracy. Say "dataset records" rather than "verified SPICE records" and "rapid estimates" rather than measured millisecond inference until confirmed. In-bound feature values do not guarantee a physically plausible combination. No circuit topology, frequency or technology node is explicitly modeled. A random split may be optimistic if related generated configurations occur across splits. Final results should be verified independently before use in engineering decisions.

## Validation status

Preprocessing, EDA, training and evaluation ran successfully on the supplied CSV. All five backend pytest tests passed. Python source compiled successfully, including dashboard scripts. Streamlit was not installed and could not be retrieved in the build environment, so the live UI and browser interactions have not been runtime-tested here. Run Streamlit locally to verify the seven modules.
