
# Wind Power Forecasting in Orkney

This project implements a reproducible machine learning pipeline 
for forecasting wind power generation in Orkney using historical 
power generation and weather forecast data.

The workflow covers data alignment, missing value handling, 
feature engineering, model training and evaluation, experiment 
tracking, model registration, and serving with MLflow.

## Approach

1. Remove negative power measurements, aggregate power to three-hour means, and join weather observations by timestamp.
2. Drop rows with missing modeling inputs or targets and reserve the final 20% of observations as a chronological test set.
3. Compare four feature representations: wind speed alone; speed with sine/cosine wind direction; wind-vector components; and speed with wind-vector components.
4. Tune five regression model families using a shared five-fold `TimeSeriesSplit`, with 56 observations per validation fold.
5. Select each model family's best configuration by cross-validation RMSE, then select the overall winner using the same criterion.
6. Evaluate the winner on the held-out test period, refit it on all historical data, and forecast the weather inputs in `future.csv`.
7. Log experiments and artifacts and register the final pipeline as `OrkneyWindPowerForecaster`.

Preprocessing and estimation are combined in scikit-learn pipelines so scaling and polynomial transformations are fitted within each training fold.

### Models and Evaluation

- Linear regression
- Polynomial regression with Ridge regularization
- Random forest
- RBF support vector regression
- Gradient boosting

Evaluation uses MAE, RMSE, and R². The grid-search result table ranks candidates by MAE, while model selection uses RMSE.

## Quick Start

Use Python 3.14 and run commands from the repository root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install uv
```

Run all subsequent commands from the project root directory.

## 3. Running the Project

The training script evaluates five regression models:

- Linear Regression
- Polynomial Ridge Regression
- Random Forest
- Support Vector Regression (SVR)
- Gradient Boosting

Each model is evaluated across four wind feature representations 
and its predefined hyperparameter search space using five-fold 
time-series cross-validation.

### Option 1: Run directly

```bash
python script.py
```

### Option 2: Run as an MLflow Project

```bash
export MLFLOW_TRACKING_URI=sqlite:///mlflow.db

mlflow run . \
    --experiment-name WindPower-ProjectRuns
```

The `MLproject` file defines the project entry point, while 
`python_env.yaml` and `requirements.txt` specify the execution 
environment and package dependencies.

The workflow selects the model with the lowest cross-validation 
RMSE, evaluates it on the held-out test set, refits it on all 
historical data, generates future predictions, and registers 
the final model.

## 4. Missing Value Handling

Missing predictor values are handled before feature engineering 
and scaling.

The preprocessing strategy consists of:

- Linear interpolation for wind speed and circular interpolation 
  for wind direction, with a maximum gap of 12 hours.
- Forward filling with a maximum lookback window of 6 hours.
- Training-set median wind speed and most frequent wind direction 
  as fallbacks.
- No prediction when both predictors are missing.

Temporal imputation requires explicitly supplied timestamped 
weather context that is available at prediction time.

For local predictions, temporal context can be supplied through:

```python
predictions = model.predict(
    X,
    available_context=weather_context
)
```

Both DataFrames must contain the relevant weather predictors 
and datetime indices. The caller is responsible for ensuring 
that the supplied context is available at prediction time.

The REST endpoint currently accepts only wind speed and direction. 
Therefore, median or mode imputation is used when one predictor 
is missing.

## 5. Experiment Tracking

Experiments are organised by model type. Each experiment logs 
its champion model's parameters, training and cross-validation 
metrics, search grid, cross-validation results, and fitted pipeline.

The `WindPower-FinalSelection` experiment contains five champion 
runs for direct comparison. The overall best model is evaluated 
on the held-out test set and registered as 
`OrkneyWindPowerForecaster`.

Start the MLflow UI:

```bash
mlflow ui \
    --backend-store-uri sqlite:///mlflow.db \
    --port 5001
```

Open http://127.0.0.1:5001 in a browser to inspect the experiments, 
runs, metrics, parameters, artifacts, and registered models.

## 6. Model Serving

After model registration, start the prediction server:

```bash
MLFLOW_TRACKING_URI=sqlite:///fresh_mlflow.db python script.py
```

Use the same tracking URI when opening the UI or accessing the registered model.

## Outputs

| Path | Contents |
| --- | --- |
| `outputs/model_comparison.csv` | Cross-validation results for the five family winners |
| `outputs/test_predictions.csv` | Observed and predicted power for the held-out period |
| `outputs/future_predictions.csv` | Future weather inputs with `Predicted_Total` |
| `plots/eda_plots.png` | Exploratory wind and power plots |
| `plots/test_predictions.png` | Test-period predictions versus observations |
| MLflow registry | Final refitted pipeline, input signature, and example input |

The script also prints the selected model, test metrics, and first ten future predictions.

## Repository Structure

```text
├── README.md          # Project overview and usage
├── script.py          # Data preparation, training, evaluation, and registration
├── MLproject          # MLflow Project entry point
├── python_env.yaml    # MLflow-managed Python environment
├── requirements.txt   # Pinned dependencies
├── .gitignore         # Excludes local environments and experiment artifacts
└── data/
    ├── power.csv      # Historical power production
    ├── weather.csv    # Historical weather inputs
    └── future.csv     # Weather inputs for forecasting
```

## Scope and Limitations

This repository implements a local training and model-registration workflow. The training script does not start a prediction API; model serving is a separate step.

Missing training rows are dropped rather than imputed. A persistence baseline, additional historical-window comparisons, and deployment validation would strengthen the evaluation. Chronological splitting preserves temporal order, but operational use also requires checking forecast issue times and target-window alignment against the actual prediction horizon.

The full training search has not been rerun as part of preparing this public copy. Report quantitative performance from a reproducible run with its configuration and artifacts.
