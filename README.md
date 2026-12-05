# Credit Default Risk Prediction — MLOps

End-to-end MLOps project for predicting whether a credit card client will default on their next payment. The project covers data preparation, model training, experiment tracking, model registry, data and pipeline versioning, a FastAPI inference service, Docker packaging, CI/CD, data drift monitoring, and on-demand retraining.

---

## Stack

| Layer | Tool |
|---|---|
| Modeling | scikit-learn (Logistic Regression, Random Forest) |
| Experiment tracking | MLflow on DagsHub |
| Model registry | MLflow Model Registry |
| Data / pipeline versioning | DVC with a DagsHub remote |
| API | FastAPI + Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Monitoring | Evidently |
| CI/CD | GitHub Actions |
| Packaging | Docker |

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml        # CI/CD pipeline
├── data/
│   ├── UCI_Credit_Card.csv.dvc     # DVC pointer for the dataset
│   └── .gitignore                  # Ignores the raw CSV
├── frontend/                       # Web UI served by FastAPI
├── src/
│   ├── api.py                      # FastAPI inference service
│   ├── model.py                    # Model and preprocessing builders
│   ├── preprocess.py               # Cleaning and feature engineering
│   ├── train.py                    # Training + MLflow tracking + registry
│   ├── monitoring.py               # Evidently data drift monitoring
│   ├── retraining.py               # Retraining + quality gate + registry
│   └── retrain_if_needed.py        # Drift-triggered retraining
├── tests/                          # Pytest test suite
├── dvc.yaml                        # train -> monitor pipeline
├── dvc.lock
├── Dockerfile
├── requirements.txt                # API/runtime dependencies
├── requirements-notebook.txt       # Training, monitoring, notebook dependencies
└── credit_default_risk_prediction.ipynb
```

Generated locally and excluded from Git:

```text
model.pkl
model_version.txt
mlflow.db
mlruns/
mlflow/
reports/
```

---

## Dataset

The project uses the **UCI Default of Credit Card Clients** dataset:

- 30,000 clients and 25 columns
- Binary target: default payment next month (`0` = no default, `1` = default)
- Source: <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>

The raw CSV is tracked by DVC, not Git. To restore it:

```bash
dvc pull
```

If you do not have access to the DVC remote, place the CSV manually at:

```text
data/UCI_Credit_Card.csv
```

The preprocessing code accepts both common target-column names:

- `default.payment.next.month`
- `default payment next month`

---

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements-notebook.txt
```

For the API only:

```bash
pip install -r requirements.txt
```

---

## Training Pipeline

The DVC pipeline has two stages:

```text
train ──> monitor
```

Run the full pipeline:

```bash
dvc repro
```

Run only training:

```bash
python src/train.py
```

Training:

1. Loads and cleans the dataset.
2. Creates engineered features: `PAY_AVG`, `PAY_DELAY_COUNT`, `AVG_BILL`, `AVG_PAYMENT`, `AVG_UTILIZATION`.
3. Splits the data into 80% train / 20% test with stratification.
4. Trains Logistic Regression and Random Forest pipelines.
5. Logs parameters, metrics, and models to MLflow.
6. Selects the model with the highest ROC-AUC.
7. Enforces a quality gate: ROC-AUC must be at least `0.70`.
8. Registers the best model as `CreditDefaultBestModel`.
9. Writes `model.pkl` and `model_version.txt` for deployment.

### MLflow configuration

Training uses DagsHub MLflow by default:

```text
https://dagshub.com/vanessaconstantia/Credit-Default-MLOps.mlflow
```

Override it with:

```bash
export MLFLOW_TRACKING_URI="<your-tracking-uri>"
export MLFLOW_TRACKING_USERNAME="<username>"
export MLFLOW_TRACKING_PASSWORD="<token>"
```

For a local SQLite store:

```bash
export MLFLOW_TRACKING_URI="sqlite:///mlflow.db"
```

Models are logged with `serialization_format="cloudpickle"` because MLflow 3's default `skops` format rejects scikit-learn tree objects.

---

## Data Drift Monitoring

`src/monitoring.py` uses Evidently's `DataDriftPreset`:

- **Reference data:** the held-out test split from the training pipeline.
- **Current data:** the same split with simulated changes in financial behavior:
  - lower credit limits
  - higher average payment status
  - more delayed payments
  - higher credit utilization
- **Model outputs:** default prediction and default probability are included as monitored columns.

Run monitoring:

```bash
python src/monitoring.py
```

or through DVC:

```bash
dvc repro monitor
```

Outputs:

```text
reports/data_drift_report.html     # Full Evidently report
reports/monitoring_status.json     # Machine-readable summary
```

Status thresholds:

| Drift percentage | Status |
|---|---|
| `< 20%` | `NORMAL` |
| `20% – 29.9%` | `WARNING` |
| `>= 30%` | `CRITICAL` |

The JSON summary contains the status, number of monitored and drifted columns, drift percentage, drifted feature names, thresholds, and the report path.

The `reports/` directory is generated locally and excluded from Git. In CI it is uploaded as the `data-drift-report` artifact.

---

## Retraining

`src/retraining.py` retrains both candidate models on the labeled dataset:

```bash
python src/retraining.py
```

The script:

1. Validates that the dataset contains the target labels.
2. Rebuilds the train/test split with the same seed.
3. Trains Logistic Regression and Random Forest.
4. Compares them by ROC-AUC.
5. Applies the `0.70` ROC-AUC quality gate.
6. Registers the best candidate in MLflow.
7. Replaces `model.pkl` and updates `model_version.txt` only after successful registration.

To retrain only when monitoring reports drift:

```bash
python src/retrain_if_needed.py
```

The command reads `reports/monitoring_status.json`, skips retraining for `NORMAL`, and starts `src/retraining.py` for `WARNING` or `CRITICAL`. To retrain regardless of monitoring status:

```bash
python src/retrain_if_needed.py --force
```

Retraining is intentionally **not** part of CI because it changes the registered model. Run it manually or from a separate scheduled/manual workflow when monitoring reports `WARNING` or `CRITICAL`.

Required environment variables:

```bash
export MLFLOW_TRACKING_URI="https://dagshub.com/vanessaconstantia/Credit-Default-MLOps.mlflow"
export MLFLOW_TRACKING_USERNAME="<username>"
export MLFLOW_TRACKING_PASSWORD="<token>"
```

---

## API

Run the service from the repository root:

```bash
uvicorn src.api:app --reload
```

Open:

- Web UI: <http://127.0.0.1:8000>
- Interactive docs: <http://127.0.0.1:8000/docs>

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Serves the prediction form |
| `GET` | `/health` | Model status and registered model version |
| `POST` | `/predict` | Predicts default risk |
| `GET` | `/frontend/*` | Static frontend assets |

### Health check

```bash
curl http://127.0.0.1:8000/health
```

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_file": "/path/to/model.pkl",
  "model_version": "6"
}
```

### Prediction example

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "LIMIT_BAL": 20000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 24,
    "PAY_1": 2,
    "PAY_2": 2,
    "PAY_3": -1,
    "PAY_4": -1,
    "PAY_5": -2,
    "PAY_6": -2,
    "BILL_AMT1": 3913,
    "BILL_AMT2": 3102,
    "BILL_AMT3": 689,
    "BILL_AMT4": 0,
    "BILL_AMT5": 0,
    "BILL_AMT6": 0,
    "PAY_AMT1": 0,
    "PAY_AMT2": 689,
    "PAY_AMT3": 0,
    "PAY_AMT4": 0,
    "PAY_AMT5": 0,
    "PAY_AMT6": 0
  }'
```

Response:

```json
{
  "prediction": 1,
  "probability_default": 0.85,
  "risk": "High Risk"
}
```

---

## Docker

The image contains the API, frontend, trained model, and model version file.

```bash
docker build -t credit-default-api .
docker run --rm -p 8000:8000 credit-default-api
```

The container reads the `PORT` environment variable and defaults to `8000`:

```bash
docker run --rm -p 8080:8080 -e PORT=8080 credit-default-api
```

---

## CI/CD

`.github/workflows/ci.yml` runs on pushes and pull requests to `main`:

1. Installs dependencies and DVC.
2. Validates the DagsHub secrets.
3. Configures DVC remote credentials.
4. Verifies DagsHub object access.
5. Pulls the dataset with `dvc pull`.
6. Runs the test suite.
7. Runs `dvc repro` (training + monitoring) with MLflow credentials.
8. Verifies the model, version file, and monitoring report.
9. Uploads the monitoring report as an artifact.
10. Builds the Docker image and tests the `/health` endpoint in a container.

---

## Notebook

`credit_default_risk_prediction.ipynb` contains the exploratory analysis and the original modeling walkthrough:

1. Data loading and cleaning
2. Exploratory data analysis
3. Preprocessing and feature engineering
4. Model development
5. MLflow experiment tracking
6. Model selection and registry
7. Git and DVC dataset versioning

Start Jupyter from the repository root so that `data/UCI_Credit_Card.csv` and the requirements file are found:

```bash
jupyter lab credit_default_risk_prediction.ipynb
```

---

## Tests

```bash
PYTHONPATH=. pytest tests/ -v
```

The tests cover:

- data cleaning and code normalization
- duplicate removal
- engineered feature creation
- model fitting for both candidate models
- binary prediction output
- monitoring status thresholds and drift simulation
- drift-triggered retraining decisions

---

## Baseline Results

Example notebook run on the UCI dataset. Results may vary slightly by environment and library version.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8116 | 0.6719 | 0.2903 | 0.4055 | 0.7496 |
| Random Forest | 0.8128 | 0.6304 | 0.3718 | 0.4677 | 0.7629 |

The Random Forest is typically selected by ROC-AUC and registered as `CreditDefaultBestModel`.

---

## Troubleshooting

### Dataset not found

Restore it with `dvc pull` or place it at `data/UCI_Credit_Card.csv`.

### MLflow authentication failed

Set `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`, or use a local SQLite tracking URI while developing.

### DVC remote authentication failed

Configure the DagsHub credentials locally:

```bash
dvc remote modify --local dagshub auth basic
dvc remote modify --local dagshub user "<username>"
dvc remote modify --local dagshub password "<token>"
```

### `model_version.txt` missing

Run `python src/train.py` or `dvc repro`. The API reports `"model_version": "unknown"` when the file is absent, but Docker images should include it.

### Monitoring report not generated

Install the monitoring dependencies and run:

```bash
pip install -r requirements-notebook.txt
python src/monitoring.py
```
