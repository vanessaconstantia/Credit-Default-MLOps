# Credit Default Risk Prediction — MLOps

End-to-end MLOps project for predicting whether a credit card client will default on their next payment. The repository covers data versioning, preprocessing, model training, experiment tracking, model registry, batch inference, a FastAPI web service, Docker and Vercel deployments, event-driven data drift monitoring, and conditional retraining.

The system does **not** promote models automatically. A new candidate is registered in MLflow after passing a quality gate, while the production `champion` alias is changed manually after review.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Architecture](#architecture)
3. [Technology Stack](#technology-stack)
4. [Repository Structure](#repository-structure)
5. [Dataset](#dataset)
6. [Setup](#setup)
7. [Environment Variables](#environment-variables)
8. [Source Code Reference (`src/`)](#source-code-reference-src)
9. [Airflow Orchestration (`dags/`)](#airflow-orchestration-dags)
10. [DVC Pipeline](#dvc-pipeline)
11. [Frontend (`frontend/`)](#frontend-frontend)
12. [Utility Scripts (`scripts/`)](#utility-scripts-scripts)
13. [Tests (`tests/`)](#tests-tests)
14. [CI/CD (`.github/workflows/`)](#cicd-githubworkflows)
15. [Docker and Deployment](#docker-and-deployment)
16. [Notebook (`notebooks/`)](#notebook-notebooks)
17. [Generated Artifacts](#generated-artifacts)
18. [Model Lifecycle and Quality Gates](#model-lifecycle-and-quality-gates)
19. [Baseline Results](#baseline-results)
20. [Common Commands](#common-commands)
21. [Troubleshooting](#troubleshooting)
22. [Implementation Notes](#implementation-notes)
23. [Security Notes](#security-notes)

---

## Project Overview

The project implements the full lifecycle of a credit default model:

- **Data**: the UCI Default of Credit Card Clients dataset, tracked with DVC and stored on a DagsHub remote.
- **Preprocessing**: column normalization, duplicate removal, category cleanup, and five engineered financial features.
- **Training**: Logistic Regression and Random Forest pipelines, evaluated with accuracy, precision, recall, F1-score, and ROC-AUC.
- **Tracking**: MLflow on DagsHub, with every run's parameters, metrics, and model artifact logged.
- **Registry**: the best candidate is registered as `CreditDefaultBestModel`; the production model is addressed through the `champion` alias.
- **Serving**: FastAPI serves a web form and a JSON prediction API; predictions are logged to Supabase/PostgreSQL.
- **Monitoring**: Evidently compares the training reference distribution with recent production prediction logs in batches.
- **Retraining**: critical drift triggers conditional retraining, which registers a candidate but leaves production untouched.
- **Orchestration**: Airflow checks every 15 minutes whether a new batch of 50 predictions is available.
- **Delivery**: GitHub Actions runs tests, downloads the champion, builds and tests Docker, pushes images, and deploys to Vercel.

---

## Architecture

```text
                    ┌──────────────────────────────┐
                    │  data/UCI_Credit_Card.csv    │
                    │  (DVC → DagsHub remote)      │
                    └──────────────┬───────────────┘
                                   │
                                   ▼
                  ┌────────────────────────────────┐
                  │  src/preprocess.py             │
                  │  clean + feature engineering   │
                  └──────────────┬─────────────────┘
                                 │
                                 ▼
                  ┌────────────────────────────────┐
                  │  src/train.py                  │
                  │  LR + RF → best candidate      │
                  │  quality gate vs champion      │
                  └──────────────┬─────────────────┘
                                 │
              ┌──────────────────┴──────────────────┐
              ▼                                     ▼
   ┌─────────────────────┐               ┌───────────────────────┐
   │ candidate_model.pkl │               │ MLflow Model Registry │
   │ candidate_version   │               │ CreditDefaultBestModel│
   └─────────────────────┘               │ alias: champion       │
                                         └───────────┬───────────┘
                                                     │
                                                     ▼
                                      ┌──────────────────────────┐
                                      │ GitHub Actions deployment│
                                      │ Docker → GHCR/Docker Hub │
                                      │ Vercel → FastAPI         │
                                      └────────────┬─────────────┘
                                                   │
                                                   ▼
                                      ┌──────────────────────────┐
                                      │ frontend/ + src/api.py   │
                                      │ POST /predict            │
                                      └────────────┬─────────────┘
                                                   │ inserts logs
                                                   ▼
                                      ┌──────────────────────────┐
                                      │ Supabase prediction_logs │
                                      │ + monitoring_state       │
                                      └────────────┬─────────────┘
                                                   │ batch of 50
                                                   ▼
                                      ┌──────────────────────────┐
                                      │ Airflow DAG (every 15 m) │
                                      │ check → monitor → retrain│
                                      └────────────┬─────────────┘
                                                   │ critical drift
                                                   ▼
                                      ┌──────────────────────────┐
                                      │ src/retraining.py        │
                                      │ register candidate only  │
                                      └──────────────────────────┘
```

---

## Technology Stack

| Layer | Tools |
|---|---|
| Data versioning | DVC, DagsHub remote |
| Data processing | pandas, NumPy |
| Modeling | scikit-learn 1.9.0 (Logistic Regression, Random Forest) |
| Experiment tracking | MLflow 3.18.0 on DagsHub |
| Model registry | MLflow Model Registry, `champion` alias |
| Monitoring | Evidently 0.7.23 (`DataDriftPreset`) |
| Orchestration | Apache Airflow 3.4.0 (`airflow.sdk`) |
| API | FastAPI, Uvicorn, Pydantic |
| Frontend | HTML, CSS, vanilla JavaScript |
| Prediction storage | Supabase (PostgreSQL) via `psycopg` 3 |
| Testing | pytest |
| CI/CD | GitHub Actions |
| Packaging | Docker (Python 3.11-slim) |
| Hosting | GitHub Container Registry, Docker Hub, Vercel |

---

## Repository Structure

```text
credit_default/
├── .github/
│   └── workflows/
│       ├── ci.yml                     # Test + deploy pipeline
│       └── weekly-monitoring.yml      # Manual monitoring/retraining workflow
│
├── .dvc/                              # DVC metadata (config.local and cache ignored by Git)
├── .vercel/                           # Vercel project link (ignored by Git)
│
├── airflow/                           # Local Airflow 3 home (ignored by Git)
│   ├── airflow.cfg                    # Local Airflow configuration
│   ├── airflow.db                     # Local Airflow metadata database
│   └── logs/                          # Airflow task logs
│
├── dags/
│   └── credit_default_pipeline.py     # Airflow DAG: threshold → drift → retrain → checkpoint
│
├── data/
│   ├── .gitignore                     # Ignores the raw CSV
│   ├── UCI_Credit_Card.csv            # Raw dataset (restored with `dvc pull`)
│   └── UCI_Credit_Card.csv.dvc        # DVC pointer (MD5 + size)
│
├── frontend/
│   ├── index.html                     # Prediction form and result card
│   ├── script.js                      # Form submit → POST /predict → render result
│   └── style.css                      # Responsive UI styling and risk badges
│
├── notebooks/
│   └── credit_default_risk_prediction.ipynb   # EDA, modeling, MLflow, DVC walkthrough
│
├── reports/                           # Generated monitoring/retraining outputs (ignored by Git)
│   ├── data_drift_report.html
│   ├── monitoring_status.json
│   └── retraining_status.json
│
├── scripts/
│   └── generate_simulated_predictions.py      # Send 50 records to the local API
│
├── src/
│   ├── __init__.py                    # Makes `src` a package
│   ├── preprocess.py                  # Cleaning and feature engineering
│   ├── model.py                       # Pipeline builders for LR and RF
│   ├── train.py                       # Training, MLflow logging, quality gate, registry
│   ├── api.py                         # FastAPI inference service + Supabase logging
│   ├── monitoring.py                  # Evidently drift monitoring from production logs
│   ├── retraining.py                  # Candidate retraining, quality gate, registration
│   ├── retrain_if_needed.py           # Reads monitoring status and triggers retraining
│   ├── check_batch_threshold.py       # Counts new production logs since checkpoint
│   └── generate_test_batch.py         # Inserts synthetic prediction logs for testing
│
├── tests/
│   ├── test_preprocess.py             # Cleaning and feature engineering tests
│   ├── test_model.py                  # Model fitting and binary output tests
│   ├── test_monitoring.py             # Status thresholds and insufficient-data test
│   └── test_retraining.py             # Metric evaluation test
│
├── mlflow/                            # Local MLflow artifacts (ignored by Git)
├── mlruns/                            # Local MLflow runs (ignored by Git)
├── ml-venv/                           # Local Python 3.12 ML environment (ignored by Git)
├── airflow-venv/                      # Local Airflow 3.4.0 environment (ignored by Git)
│
├── candidate_model.pkl                # Generated candidate artifact (ignored by Git)
├── candidate_model_version.txt        # Generated candidate version (ignored by Git)
├── model.pkl                          # Production artifact served by the API (ignored by Git)
├── model_version.txt                  # Version of the production artifact (ignored by Git)
├── mlflow.db                          # Local MLflow SQLite store (ignored by Git)
│
├── dvc.yaml                           # DVC stages: train → monitor
├── dvc.lock                           # Locked dependencies and outputs
├── Dockerfile                         # API image definition
├── requirements.txt                   # API, monitoring, and MLflow runtime dependencies
├── requirements-notebook.txt          # Full analysis, MLflow, Evidently, pytest stack
├── pyproject.toml                     # Project metadata, Vercel entrypoint, pytest config
├── vercel.json                        # Vercel function bundling exclusions
├── .env / .env.local                  # Local secrets (never committed)
├── .gitignore
├── .dvcignore
├── .dockerignore
├── .vercelignore
├── test_candidate_model.py            # Manual candidate smoke test (hardcoded version)
└── README.md
```

Folders that are generated locally and ignored by Git: `mlruns/`, `mlflow/`, `reports/`, `airflow/`, `ml-venv/`, `airflow-venv/`, `.vercel/`, and the model artifacts.

---

## Dataset

**UCI Default of Credit Card Clients**

- Source: <https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients>
- 30,000 clients, 25 columns.
- Binary target: default payment next month (`0` = no default, `1` = default).
- The notebook reports 35 duplicate rows (excluding `ID`) and 345 invalid `EDUCATION` codes; after cleaning, 29,965 rows remain.
- The target is imbalanced: approximately 77.9% non-default and 22.1% default.

The raw CSV is tracked by DVC, not Git. The pointer in `data/UCI_Credit_Card.csv.dvc` references MD5 `940b416bb13a9b24bb5c9e1589284005` and 2,862,995 bytes.

Restore the file:

```bash
dvc pull
```

Or place it manually at:

```text
data/UCI_Credit_Card.csv
```

The preprocessing code accepts both target-column spellings found in public copies of the dataset:

- `default.payment.next.month`
- `default payment next month`

### Raw columns used by the model

| Group | Columns |
|---|---|
| Applicant | `LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE` |
| Payment status | `PAY_1` … `PAY_6` (`PAY_0` is renamed to `PAY_1`) |
| Bill amounts | `BILL_AMT1` … `BILL_AMT6` |
| Payment amounts | `PAY_AMT1` … `PAY_AMT6` |
| Target | `default.payment.next.month` → `default` |

`ID` is used only for duplicate detection and is dropped before training.

---

## Setup

### Prerequisites

- Python 3.12 (matches `pyproject.toml` and CI)
- Git
- DVC with HTTP support
- Docker (optional, for the container workflow)
- Airflow 3.4.0 (optional, for orchestration)

### Local environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install --upgrade pip
pip install -r requirements-notebook.txt
pip install -r requirements.txt
```

For the API only:

```bash
pip install -r requirements.txt
```

The repository also contains two pre-built local environments used during development:

- `ml-venv/` — Python 3.12 with the ML stack; the Airflow DAG calls `ml-venv/bin/python`.
- `airflow-venv/` — Airflow 3.4.0 installation.

They are ignored by Git and are not required if you recreate the environments yourself.

### Get the data

```bash
dvc pull
```

If the DVC remote is not configured, see [DVC Pipeline](#dvc-pipeline) and [Troubleshooting](#troubleshooting).

---

## Environment Variables

Create a `.env` file in the repository root. The API calls `load_dotenv()` at import time, the Airflow DAG sources `.env` before each command, and CI injects the same values as GitHub secrets.

| Variable | Used by | Purpose |
|---|---|---|
| `DATABASE_URL` | API, monitoring, Airflow, weekly workflow | PostgreSQL/Supabase connection string. Required for prediction logging, checkpoint reads, and threshold counting. |
| `MLFLOW_TRACKING_URI` | Training, retraining, CI, DAG | MLflow tracking server. Defaults to the DagsHub URI in code. |
| `MLFLOW_TRACKING_USERNAME` | MLflow client | MLflow/DagsHub username. |
| `MLFLOW_TRACKING_PASSWORD` | MLflow client | MLflow/DagsHub token. |
| `DAGSHUB_USERNAME` | Airflow DAG, DVC | DagsHub username; the DAG maps it to `MLFLOW_TRACKING_USERNAME`. |
| `DAGSHUB_TOKEN` | Airflow DAG, DVC | DagsHub token; the DAG maps it to `MLFLOW_TRACKING_PASSWORD`. |
| `SUPABASE_URL` | Weekly monitoring workflow | Supabase REST endpoint used to update the checkpoint. |
| `SUPABASE_SECRET_KEY` | Weekly monitoring workflow | Supabase service key for the REST checkpoint update. |
| `PORT` | Docker | Uvicorn port; defaults to `8000`. |

Example `.env` (replace placeholders, never commit it):

```bash
DATABASE_URL="postgresql://user:password@host:5432/postgres?sslmode=require"
MLFLOW_TRACKING_URI="https://dagshub.com/vanessaconstantia/Credit-Default-MLOps.mlflow"
MLFLOW_TRACKING_USERNAME="your-dagshub-username"
MLFLOW_TRACKING_PASSWORD="your-dagshub-token"
DAGSHUB_USERNAME="your-dagshub-username"
DAGSHUB_TOKEN="your-dagshub-token"
```

For a purely local MLflow store during development:

```bash
export MLFLOW_TRACKING_URI="sqlite:///mlflow.db"
```

### Supabase tables expected by the code

`prediction_logs`:

| Column | Type / meaning |
|---|---|
| `id` | Record identifier (UUID in the current deployment) |
| `created_at` | Insert timestamp, used for checkpoint pagination |
| `input_features` | JSONB payload of the 23 raw application fields |
| `prediction` | Integer `0` or `1` |
| `probability_default` | Float probability from `predict_proba` |
| `risk` | `Low Risk`, `Medium Risk`, or `High Risk` |
| `model_version` | Value of `model_version.txt` at prediction time |

`monitoring_state`:

| Column | Type / meaning |
|---|---|
| `id` | Always `1` (single checkpoint row) |
| `last_successful_monitoring_at` | Timestamp of the last monitored prediction |
| `last_successful_prediction_id` | ID of the last monitored prediction |
| `monitoring_status` | Last status written by the checkpoint task |
| `last_triggered_at` | Reset to `NULL` when the checkpoint advances |

The API and monitoring code use `sslmode=require` and a 10-second connection timeout.

---

## Source Code Reference (`src/`)

### `src/preprocess.py`

Shared preprocessing used by training, monitoring, and the API.

| Function | Description |
|---|---|
| `clean_data(df)` | Renames `PAY_0` → `PAY_1`; renames either target spelling → `default`; removes duplicates while excluding `ID`; maps `EDUCATION` codes `0/5/6` → `4`; maps `MARRIAGE` `0` → `3`. |
| `feature_engineering(df)` | Adds the five engineered features listed below. |
| `prepare_data(df)` | Runs `feature_engineering(clean_data(df))`, returns `X` (all columns except `default` and `ID`) and `y = df["default"]`. |

Constants:

- `PAY_COLS = PAY_1 … PAY_6`
- `BILL_COLS = BILL_AMT1 … BILL_AMT6`
- `PAYMENT_COLS = PAY_AMT1 … PAY_AMT6`

Engineered features:

| Feature | Formula |
|---|---|
| `PAY_AVG` | Mean of the six payment-status values |
| `PAY_DELAY_COUNT` | Count of payment-status values greater than 0 |
| `AVG_BILL` | Mean of the six bill amounts |
| `AVG_PAYMENT` | Mean of the six payment amounts |
| `AVG_UTILIZATION` | `AVG_BILL / LIMIT_BAL`, with zero limits and infinities converted to 0 |

The final feature matrix has **28 features**: 25 numerical and 3 categorical (`SEX`, `EDUCATION`, `MARRIAGE`).

### `src/model.py`

Defines the reusable scikit-learn pipelines.

| Function | Pipeline |
|---|---|
| `build_preprocessor(numerical_features)` | `ColumnTransformer`: `StandardScaler` on numerical columns + `OneHotEncoder(handle_unknown="ignore")` on `SEX`, `EDUCATION`, `MARRIAGE`. |
| `build_logistic_regression(numerical_features)` | Preprocessor + `LogisticRegression(max_iter=1000, random_state=42)`. |
| `build_random_forest(numerical_features)` | Preprocessor + `RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)`. |

`CATEGORICAL_FEATURES = ["SEX", "EDUCATION", "MARRIAGE"]`.

The preprocessing step is fitted inside the pipeline, so the same transformations are applied automatically at inference and no separate scaler artifact is needed.

### `src/train.py`

The main training entry point.

**Configuration**

| Item | Value |
|---|---|
| Data path | `data/UCI_Credit_Card.csv` |
| Candidate artifact | `candidate_model.pkl` |
| Candidate version file | `candidate_model_version.txt` |
| MLflow experiment | `Credit Default Prediction` |
| Registered model | `CreditDefaultBestModel` |
| Absolute quality gate | ROC-AUC ≥ `0.70` |
| MLflow URI | `MLFLOW_TRACKING_URI` or the DagsHub default |

**Flow**

1. Verifies the dataset exists and loads it.
2. Calls `prepare_data`.
3. Splits 80/20 with `random_state=42` and `stratify=y`.
4. Builds Logistic Regression and Random Forest pipelines.
5. Trains each model in its own MLflow run and logs:
   - params: `model`, `test_size`, `random_state`, and `max_iter` or `n_estimators`;
   - metrics: accuracy, precision, recall, F1-score, ROC-AUC;
   - artifact: the fitted model with `serialization_format="cloudpickle"`.
6. Selects the candidate with the highest ROC-AUC.
7. Loads the current production champion from the MLflow alias `models:/CreditDefaultBestModel@champion` and evaluates it on the same test split.
8. Applies the quality gate: candidate ROC-AUC must be at least `max(0.70, champion ROC-AUC)`.
9. On failure: prints the reason and raises `RuntimeError`; the champion and existing candidate artifacts are left unchanged.
10. On success: writes `candidate_model.pkl`, registers the model in MLflow, and writes the new version to `candidate_model_version.txt`.
11. **Does not** change the `champion` alias and **does not** write `model.pkl`.

`cloudpickle` is used because MLflow 3's default `skops` serialization rejects scikit-learn tree objects.

**Important:** the training stage assumes a `champion` alias already exists, because it always loads the champion for comparison. Bootstrap a champion in MLflow before running `dvc repro` or `python src/train.py` for the first time.

### `src/api.py`

FastAPI inference service. Run it from the repository root:

```bash
uvicorn src.api:app --reload
```

**Application behavior**

- Loads `.env` at import time.
- Resolves paths relative to the repository root:
  - `frontend/`
  - `model.pkl`
  - `model_version.txt`
- Loads the model once with `functools.lru_cache`.
- Raises HTTP 503 from `get_model()` if the model cannot be loaded.
- Serves the frontend at `/` and mounts static assets at `/frontend`.
- Logs every successful prediction to Supabase when `DATABASE_URL` is configured.
- Prediction logging failures are caught and returned as `log_saved: false`; they do not fail the prediction request.

**Endpoints**

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Serves `frontend/index.html` |
| `GET` | `/health` | Reports model availability and `model_version.txt` contents |
| `GET` | `/db-check` | Connects to PostgreSQL, returns database name, schema, and row count of `prediction_logs` |
| `POST` | `/predict` | Validates an application, runs preprocessing and prediction, logs to Supabase |
| `GET` | `/frontend/*` | Static frontend assets |

**Request schema**

`CreditApplication` requires all 23 raw fields:

- `LIMIT_BAL`, `SEX`, `EDUCATION`, `MARRIAGE`, `AGE`
- `PAY_1` … `PAY_6`
- `BILL_AMT1` … `BILL_AMT6`
- `PAY_AMT1` … `PAY_AMT6`

**Prediction flow**

1. Convert the request to a one-row DataFrame.
2. Apply `clean_data` and `feature_engineering` (the same logic used in training).
3. Call `model.predict` and `model.predict_proba`.
4. Classify risk:

| Probability of default | Risk label |
|---|---|
| `>= 0.60` | `High Risk` |
| `0.30 – 0.5999` | `Medium Risk` |
| `< 0.30` | `Low Risk` |

5. Insert the raw input features, prediction, probability, risk label, and model version into `prediction_logs`.
6. Return the result.

**Example request**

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

**Example response**

```json
{
  "prediction": 1,
  "probability_default": 0.85,
  "risk": "High Risk",
  "log_saved": true
}
```

**Health response**

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_file": "/path/to/model.pkl",
  "model_version": "43"
}
```

If the model file is missing, `/health` returns HTTP 200 with `"status": "unhealthy"`, `"model_loaded": false`, and a `detail` field.

### `src/monitoring.py`

Event-driven drift monitoring using Evidently.

**Configuration**

| Item | Value |
|---|---|
| Reference data | Held-out 20% test split of the cleaned UCI dataset |
| Reference model | `model.pkl` |
| Current data | Next batch of production rows from `prediction_logs` |
| Batch size | 50 |
| Minimum records | 50 |
| Warning threshold | 20% of monitored columns drifted |
| Critical threshold | 30% of monitored columns drifted |
| HTML report | `reports/data_drift_report.html` |
| JSON status | `reports/monitoring_status.json` |

**Flow**

1. `load_checkpoint()` reads `last_successful_monitoring_at` and `last_successful_prediction_id` from `monitoring_state` row `id = 1`.
2. `load_reference_data()` loads the CSV, prepares features, reproduces the same 80/20 split, and loads `model.pkl`.
3. `load_production_data()` selects up to 50 new rows using a tuple comparison:

   ```sql
   WHERE (created_at, id) > (last_successful_monitoring_at, last_successful_prediction_id)
   ORDER BY created_at ASC, id ASC
   LIMIT 50
   ```

   The first run (checkpoint ID `NULL`) uses `created_at > last_successful_monitoring_at`.
4. Production `input_features` are expanded, `EDUCATION`/`MARRIAGE` codes are cleaned, and the five engineered features are added.
5. If fewer than 50 new records exist, the script writes `INSUFFICIENT_DATA` status and a placeholder HTML report, then exits without a checkpoint update.
6. Features are reindexed to the reference columns; any missing values abort the run.
7. `add_predictions()` adds `prediction` and `prediction_probability` to both reference and current data, so the report monitors **30 columns** (28 features + 2 model outputs).
8. Evidently runs `DataDriftPreset` and saves the HTML report.
9. `extract_drift_results()` reads the Evidently metric results and identifies drifted columns.
10. `determine_status()` maps the drifted percentage to `NORMAL`, `WARNING`, or `CRITICAL`.
11. The JSON status includes the batch checkpoint, thresholds, drifted feature names, and timestamp. It reports `checkpoint_updated: false`; advancing the checkpoint is handled by Airflow or the weekly workflow.

**Status thresholds**

| Drift percentage | Status |
|---|---|
| `< 20%` | `NORMAL` |
| `20% – 29.99%` | `WARNING` |
| `>= 30%` | `CRITICAL` |
| Fewer than 50 new logs | `INSUFFICIENT_DATA` |

Run it:

```bash
python src/monitoring.py
```

### `src/retraining.py`

Conditional retraining and candidate registration.

**Flow**

1. Writes `RUNNING` to `reports/retraining_status.json`.
2. Loads the current champion from MLflow by alias and records its version.
3. Loads the labeled dataset and verifies that a target column exists.
4. Rebuilds the same 80/20 split (`random_state=42`, stratified).
5. Evaluates the champion on the test split.
6. Trains Logistic Regression and Random Forest candidates in separate MLflow runs named `Conditional Retraining - <model>`.
7. Logs candidate metrics plus:
   - `champion_*` copies of the champion metrics;
   - `roc_auc_delta` and `f1_delta`.
8. Selects the candidate with the highest ROC-AUC.
9. Applies the gate `ROC-AUC >= max(0.70, champion ROC-AUC)`.
10. On failure: writes `QUALITY_GATE_FAILED`, leaves existing candidate artifacts untouched, and exits successfully.
11. On success: registers the candidate as a new `CreditDefaultBestModel` version, saves `candidate_model.pkl` and `candidate_model_version.txt` atomically, and writes `REGISTERED`.
12. **Does not** update the `champion` alias, `model.pkl`, or `model_version.txt`.

**Status values in `reports/retraining_status.json`**

| Status | Meaning |
|---|---|
| `RUNNING` | Retraining started |
| `QUALITY_GATE_FAILED` | Candidate did not beat the required ROC-AUC |
| `REGISTERED` | Candidate registered; production unchanged |
| `SKIPPED_INSUFFICIENT_DATA` | Monitoring had too few records |
| `SKIPPED_NORMAL` | No drift |
| `SKIPPED_WARNING` | Warning-level drift; retraining intentionally not triggered |

Run it manually:

```bash
python src/retraining.py
```

The atomic save uses a temporary `.pkl` and `.tmp` version file followed by `Path.replace`, so a failed write cannot leave a truncated candidate artifact.

### `src/retrain_if_needed.py`

Reads `reports/monitoring_status.json` and decides whether to call `src/retraining.py`.

| Monitoring status | Result |
|---|---|
| `INSUFFICIENT_DATA` | `SKIPPED_INSUFFICIENT_DATA` |
| `NORMAL` | `SKIPPED_NORMAL` |
| `WARNING` | `SKIPPED_WARNING` |
| `CRITICAL` | Runs `python src/retraining.py` |
| Anything else | Raises `ValueError` |

Only **CRITICAL** drift triggers retraining. WARNING is logged and skipped so the system can continue observing the batch.

```bash
python src/retrain_if_needed.py
```

This uses `sys.executable`, so run it with the environment that has the ML dependencies installed.

### `src/check_batch_threshold.py`

Counts new production predictions and prints a machine-readable JSON line that the Airflow branch task parses.

- Reads `DATABASE_URL` from the environment.
- Counts rows in `prediction_logs` newer than the checkpoint in `monitoring_state`.
- `MINIMUM_RECORDS = 50`.
- First output line: `{"record_count": N, "minimum_records": 50, "ready": true|false}`.
- Second output line: a human-readable message.

```bash
python src/check_batch_threshold.py
```

### `src/generate_test_batch.py`

Test-data utility for the monitoring pipeline.

- Requires `DATABASE_URL` and `MLFLOW_TRACKING_URI`.
- Refuses to run unless the current champion is version `21` (`EXPECTED_CHAMPION_VERSION`).
- Generates 43 synthetic applications with seed 42.
- Loads the champion from MLflow, applies the shared preprocessing, and predicts.
- Inserts records with `model_version = "TEST_AIRFLOW"`.
- Refuses to insert if any `TEST_AIRFLOW` rows already exist.
- Verifies the inserted count and prints a risk breakdown.

This utility is intended to push the new-log count toward the 50-record monitoring threshold during testing. Update the hardcoded expected version before using it against a different champion.

---

## Airflow Orchestration (`dags/`)

`dags/credit_default_pipeline.py` defines the DAG `credit_default_ml_pipeline`.

| Setting | Value |
|---|---|
| Start date | 2026-01-01, `Asia/Jakarta` |
| Schedule | `*/15 * * * *` (every 15 minutes) |
| Catchup | Disabled |
| Max active runs | 1 |
| Tags | `mlops`, `credit-default` |
| Airflow version | 3.x (`airflow.sdk`, `airflow.providers.standard`) |

### Task graph

```text
check_batch_threshold (branch)
├── validate_data ───► monitor_drift ───► conditional_retraining
│                                              │
│                                              ▼
│                                        evaluate_candidate
│                                              │
│                                              ▼
│                                        register_candidate
│                                              │
│                                              ▼
│                                     update_monitoring_checkpoint
└── skip_monitoring (if < 50 new records)
```

### Tasks

| Task | Type | What it does |
|---|---|---|
| `check_batch_threshold` | `@task.branch` | Runs `src/check_batch_threshold.py` and routes to `validate_data` or `skip_monitoring`. |
| `validate_data` | `@task` | Verifies the CSV exists, has the target column, has only `0`/`1` targets, and is non-empty. |
| `monitor_drift` | `@task` | Runs `src/monitoring.py` and verifies that `reports/monitoring_status.json` was generated. |
| `conditional_retraining` | `@task` | Runs `src/retrain_if_needed.py` and verifies the retraining status file. |
| `evaluate_candidate` | `@task` | Reads the retraining status and prints the candidate/champion comparison. It does not train or promote. |
| `register_candidate` | `@task` | If status is `REGISTERED`, queries MLflow to verify the registered version exists. Does not change the alias. |
| `update_monitoring_checkpoint` | `@task` | Advances `monitoring_state` with the batch checkpoint, status, and `last_triggered_at = NULL`. Skips when data was insufficient. |
| `skip_monitoring` | `EmptyOperator` | Leaf task used when the threshold is not met. |

### Environment assumptions

The DAG uses paths relative to the repository root and expects:

- `ml-venv/bin/python` to exist and contain the ML dependencies.
- a `.env` file in the repository root;
- the DAG to source `.env` before each command;
- `DAGSHUB_USERNAME` and `DAGSHUB_TOKEN` to be present so they can be mapped to `MLFLOW_TRACKING_USERNAME` and `MLFLOW_TRACKING_PASSWORD`;
- `data/UCI_Credit_Card.csv` and `model.pkl` to exist.

### Local Airflow setup

The local Airflow home is `airflow/` and the installed version is 3.4.0.

```bash
export AIRFLOW_HOME="$PWD/airflow"
export AIRFLOW__CORE__DAGS_FOLDER="$PWD/dags"

source airflow-venv/bin/activate
airflow standalone
```

The checked-in `airflow/airflow.cfg` points `dags_folder` at `airflow/dags`, which does not exist in this repository. Exporting `AIRFLOW__CORE__DAGS_FOLDER` (as above) or updating `dags_folder` is required for the DAG to appear.

Trigger the DAG manually:

```bash
airflow dags trigger credit_default_ml_pipeline
```

Watch it:

```bash
airflow dags list-runs -d credit_default_ml_pipeline
```

`AIRFLOW_HOME`, `airflow/airflow.db`, and `airflow/logs/` are local runtime state and are ignored by Git.

---

## DVC Pipeline

`dvc.yaml` defines two stages:

```text
train ──► monitor
```

| Stage | Command | Dependencies | Outputs |
|---|---|---|---|
| `train` | `python src/train.py` | `src/train.py`, `src/model.py`, `src/preprocess.py`, `data/UCI_Credit_Card.csv` | `candidate_model.pkl`, `candidate_model_version.txt` |
| `monitor` | `python src/monitoring.py` | `src/monitoring.py`, `src/preprocess.py`, `data/UCI_Credit_Card.csv`, `model.pkl` | `reports/monitoring_status.json` (metric, not cached) |

`dvc.lock` pins the dataset MD5 `940b416bb13a9b24bb5c9e1589284005`, the source file hashes, and the candidate artifact hash.

Run both stages:

```bash
dvc repro
```

Run one stage:

```bash
dvc repro train
dvc repro monitor
```

Important operational notes:

- `train` contacts MLflow and requires the `champion` alias to exist.
- `monitor` requires `DATABASE_URL` and at least 50 new prediction logs; otherwise it produces `INSUFFICIENT_DATA`.
- `dvc repro` is not run in the current CI workflow; CI pulls data and runs tests, while deployment downloads the champion directly from MLflow.

### DVC remote

The default remote is DagsHub:

```text
https://dagshub.com/vanessaconstantia/Credit-Default-MLOps.dvc
```

A legacy Google Drive remote is also declared in `.dvc/config`.

Configure credentials locally (stored in `.dvc/config.local`, which is ignored by Git):

```bash
dvc remote modify --local dagshub auth basic
dvc remote modify --local dagshub user "<dagshub-username>"
dvc remote modify --local dagshub password "<dagshub-token>"
```

Pull and push:

```bash
dvc pull
dvc push
```

CI performs the same credential setup using `DAGSHUB_USERNAME` and `DAGSHUB_TOKEN` secrets.

---

## Frontend (`frontend/`)

Static UI served by FastAPI. No build step or Node.js dependency.

| File | Role |
|---|---|
| `index.html` | Prediction form in four sections: applicant information, payment history, bill amounts, payment amounts. Includes a result card with risk badge, probability bar, prediction value, and reset button. |
| `script.js` | Converts form values to numbers, sends `POST /predict`, renders risk/probability/prediction, handles errors, and toggles loading state. |
| `style.css` | Responsive layout (`1080px` max width), serif headings, mobile breakpoints, and green/amber/red risk badge classes. |

Open <http://127.0.0.1:8000> after starting the API. The frontend calls the API on the same origin, so no CORS configuration is needed.

---

## Utility Scripts (`scripts/`)

### `scripts/generate_simulated_predictions.py`

Loads the local API with 50 synthetic applications.

- Target: `http://127.0.0.1:8000/predict`
- Seed: 42
- Sleeps 0.2 seconds between requests
- Validates that each response contains `prediction`, `probability_default`, `risk`, and `log_saved`
- Counts successful database logs and failures

```bash
# Start the API first
uvicorn src.api:app --reload

# In another terminal
python scripts/generate_simulated_predictions.py
```

Use this to create a 50-record batch for monitoring on a local or development database.

---

## Tests (`tests/`)

Run the suite from the repository root:

```bash
PYTHONPATH=. pytest tests/ -v
```

`pyproject.toml` already sets `pythonpath = ["."]` and `testpaths = ["tests"]`, so plain `pytest` also works.

| File | Tests |
|---|---|
| `test_preprocess.py` | `PAY_0`/target renaming, category normalization, duplicate removal excluding `ID`, creation of all five engineered features, no NaNs in engineered features. |
| `test_model.py` | Both pipelines fit on a balanced 100-row sample, predictions have the same length as the target, predictions are binary. |
| `test_monitoring.py` | `determine_status` boundary behavior at 20% and 30%, and the `INSUFFICIENT_DATA` status + placeholder report. |
| `test_retraining.py` | `evaluate()` returns perfect metrics for a dummy model with known predictions and probabilities. |

Test data requirements:

- `test_preprocess.py` and `test_model.py` read `data/UCI_Credit_Card.csv` from the repository root.
- The dataset must contain the original target column `default.payment.next.month`.
- Run `dvc pull` before the suite on a fresh checkout.
- `test_monitoring.py` and `test_retraining.py` mock paths or use only in-memory data, but the whole suite still needs the dataset for the other files.

The test suite does **not** call MLflow, Supabase, or train the full models.

---

## CI/CD (`.github/workflows/`)

### `ci.yml` — Test and production deployment

Triggers: pushes to `main` and pull requests targeting `main`.

**Job 1: Unit Testing**

1. Checkout and Python 3.12 setup.
2. Install `requirements-notebook.txt`, `requirements.txt`, `dvc[http]`, and `pytest`.
3. Validate DagsHub secrets (for pushes and same-repository PRs).
4. Configure the DVC remote with Basic auth.
5. Verify object access on the DagsHub DVC endpoint.
6. Pull the dataset with `dvc pull`.
7. Run `pytest tests/ -v`.

**Job 2: Production Deployment** (only pushes to `main`, after tests)

1. Install runtime dependencies and MLflow.
2. Download the production champion from `models:/CreditDefaultBestModel@champion`.
3. Write `model.pkl` (joblib, compressed) and `model_version.txt`.
4. Verify deployment files exist.
5. Build the Docker image.
6. Run the container and poll `/health` until it is healthy.
7. Push the image to GHCR as `ghcr.io/vanessaconstantia/credit-default-mlops:<sha>` and `:latest`.
8. Push the same image to Docker Hub using the `DOCKERHUB_IMAGE` repository variable.
9. Pull Vercel production configuration, build, and deploy.
10. Poll the deployed `/health` endpoint for `"model_loaded": true`.
11. Write a deployment summary to the GitHub Actions summary.

**Secrets and variables used**

| Name | Type | Used for |
|---|---|---|
| `DAGSHUB_USERNAME` | Secret | DVC and MLflow authentication |
| `DAGSHUB_TOKEN` | Secret | DVC and MLflow authentication |
| `DOCKERHUB_USERNAME` | Secret | Docker Hub login |
| `DOCKERHUB_TOKEN` | Secret | Docker Hub login |
| `DOCKERHUB_IMAGE` | Variable | Docker Hub repository name |
| `VERCEL_TOKEN` | Secret | Vercel CLI authentication |
| `VERCEL_ORG_ID` | Secret | Vercel project scope |
| `VERCEL_PROJECT_ID` | Secret | Vercel project |
| `GITHUB_TOKEN` | Built-in | GHCR login and push |

The deploy job sets `VERCEL_SUPPORT_LARGE_FUNCTIONS=1` because the model artifact is roughly 20 MB.

### `weekly-monitoring.yml` — Manual monitoring workflow

Despite its name, the workflow is triggered **only** by `workflow_dispatch`; there is no weekly cron schedule.

Steps:

1. Install dependencies and verify scikit-learn is exactly `1.9.0`.
2. Configure DVC credentials and pull the dataset.
3. Download the current champion from MLflow into `model.pkl`.
4. Run `src/monitoring.py` with `DATABASE_URL`.
5. Extract the monitoring status.
6. Run `src/retrain_if_needed.py` with MLflow credentials.
7. Print the monitoring JSON and upload `reports/` as an artifact.
8. Unless the status is `INSUFFICIENT_DATA`, update the Supabase checkpoint through the REST API using `SUPABASE_URL` and `SUPABASE_SECRET_KEY`.

This workflow performs the checkpoint update with an HTTP `PATCH` to `monitoring_state?id=eq.1`, while the Airflow DAG updates the same table with direct SQL.

---

## Docker and Deployment

### Dockerfile

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src ./src
COPY frontend ./frontend
COPY model.pkl ./model.pkl
COPY model_version.txt ./model_version.txt
EXPOSE 8000
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
```

Build and run locally:

```bash
docker build -t credit-default-api .
docker run --rm -p 8000:8000 credit-default-api
```

Custom port:

```bash
docker run --rm -p 8080:8080 -e PORT=8080 credit-default-api
```

The image does not include the dataset, DVC metadata, tests, notebooks, reports, or MLflow database. It requires `model.pkl` and `model_version.txt` at build time; run training or download the champion first.

For Supabase logging inside the container, pass `DATABASE_URL`:

```bash
docker run --rm -p 8000:8000 \
  -e DATABASE_URL="postgresql://..." \
  credit-default-api
```

### Vercel

`pyproject.toml` declares the serverless entrypoint:

```toml
[tool.vercel]
entrypoint = "src.api:app"
```

`vercel.json` excludes tests, notebooks, data, DVC cache, MLflow directories, and reports from the function bundle.

The model file is ignored by Git but generated by CI before `vercel build`, so the deployed function can load it. Configure `DATABASE_URL` (and any other runtime variables) in the Vercel project settings.

---

## Notebook (`notebooks/`)

`credit_default_risk_prediction.ipynb` is the exploratory and modeling walkthrough. It contains 77 cells in seven sections:

1. Data loading and cleaning — duplicate and category issues, before/after counts.
2. Exploratory data analysis — target imbalance, default rate by education and payment status, credit-limit distribution, correlation heatmap.
3. Preprocessing and feature engineering — feature definitions, train/test split, categorical/numerical split, pipeline construction.
4. Model development — Logistic Regression and Random Forest.
5. Experiment tracking with MLflow — install/configure, log both experiments, compare runs.
6. Model selection and registry — select the best model, register it, load it back, final evaluation.
7. Version control and dataset versioning — Git and DVC initialization, tracking, remote configuration, upload, and verification.

Start Jupyter from the repository root so relative data paths resolve:

```bash
jupyter lab notebooks/credit_default_risk_prediction.ipynb
```

---

## Generated Artifacts

These files are created at runtime and excluded from Git:

| Path | Produced by | Description |
|---|---|---|
| `model.pkl` | CI champion download, or manual promotion | Joblib artifact loaded by the API |
| `model_version.txt` | CI champion download, or manual promotion | Version number of the served model |
| `candidate_model.pkl` | `src/train.py`, `src/retraining.py` | Candidate artifact, not served |
| `candidate_model_version.txt` | `src/train.py`, `src/retraining.py` | Registered candidate version |
| `reports/data_drift_report.html` | `src/monitoring.py` | Full Evidently drift report |
| `reports/monitoring_status.json` | `src/monitoring.py` | Machine-readable drift status and checkpoint |
| `reports/retraining_status.json` | `src/retraining.py`, `src/retrain_if_needed.py` | Retraining decision and outcome |
| `mlflow.db`, `mlruns/`, `mlflow/` | Local MLflow usage | Local tracking store and downloaded artifacts |
| `airflow/airflow.db`, `airflow/logs/` | Airflow | Local scheduler and task logs |

Example local snapshot (values change as the pipeline runs):

- `reports/monitoring_status.json` — `CRITICAL`, 50 production records, 28 of 30 columns drifted (93.33%), checkpoint at prediction `ffe02812-...`.
- `reports/retraining_status.json` — `REGISTERED`, Random Forest, champion `21`, candidate `58`, candidate ROC-AUC `0.7629`, `production_champion_changed: false`.

These snapshots are not a source of truth; always inspect the current report files.

---

## Model Lifecycle and Quality Gates

```text
train.py / retraining.py
        │
        ├── train Logistic Regression
        ├── train Random Forest
        ├── pick best by ROC-AUC
        │
        ▼
quality gate: ROC-AUC ≥ max(0.70, champion ROC-AUC)
        │
        ├── fail → no registration, champion untouched
        │
        └── pass → register new version
                    save candidate_model.pkl
                    save candidate_model_version.txt
                    champion alias unchanged
```

Key rules:

1. **Absolute floor**: any candidate must reach ROC-AUC `0.70`.
2. **Relative gate**: a candidate must also be at least as good as the current champion on the same test split.
3. **No automatic promotion**: neither training script changes the `champion` alias or `model.pkl`.
4. **Promotion is manual**: after reviewing the candidate, set the alias in MLflow/DagsHub. For example:

   ```bash
   python - <<'PY'
   from mlflow import MlflowClient

   client = MlflowClient()
   client.set_registered_model_alias(
       "CreditDefaultBestModel",
       "champion",
       "<candidate-version>",
   )
   print("Champion alias updated.")
   PY
   ```

5. **Deployment follows the alias**: CI downloads `@champion`, writes `model.pkl` and `model_version.txt`, then builds the Docker image and Vercel deployment.
6. **Predictions are traceable**: every logged prediction stores the `model_version` that served it.

---

## Baseline Results

Example run on the UCI dataset. Results may vary slightly with library versions and environment.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8116 | 0.6719 | 0.2903 | 0.4055 | 0.7496 |
| Random Forest | 0.8128 | 0.6304 | 0.3718 | 0.4677 | 0.7629 |

The Random Forest is typically selected by ROC-AUC and is the model registered as `CreditDefaultBestModel`. The local retraining snapshot also records a Random Forest candidate with ROC-AUC `0.7629`.

---

## Common Commands

| Task | Command |
|---|---|
| Restore dataset | `dvc pull` |
| Train and register a candidate | `python src/train.py` |
| Run the DVC pipeline | `dvc repro` |
| Run monitoring | `python src/monitoring.py` |
| Retrain only on critical drift | `python src/retrain_if_needed.py` |
| Retrain manually | `python src/retraining.py` |
| Check batch size | `python src/check_batch_threshold.py` |
| Run tests | `PYTHONPATH=. pytest tests/ -v` |
| Start API | `uvicorn src.api:app --reload` |
| Start UI | Open <http://127.0.0.1:8000> |
| Generate 50 API predictions | `python scripts/generate_simulated_predictions.py` |
| Generate 43 synthetic DB logs | `python src/generate_test_batch.py` |
| Build Docker image | `docker build -t credit-default-api .` |
| Run Docker container | `docker run --rm -p 8000:8000 credit-default-api` |
| Trigger Airflow DAG | `airflow dags trigger credit_default_ml_pipeline` |
| Serve notebook | `jupyter lab notebooks/credit_default_risk_prediction.ipynb` |

---

## Troubleshooting

### Dataset not found

`FileNotFoundError: data/UCI_Credit_Card.csv` means the DVC-managed file is missing.

```bash
dvc pull
```

If the remote is unavailable, place the CSV manually at the expected path.

### MLflow authentication failed

Set both credentials:

```bash
export MLFLOW_TRACKING_USERNAME="<username>"
export MLFLOW_TRACKING_PASSWORD="<token>"
```

For local development, use `MLFLOW_TRACKING_URI="sqlite:///mlflow.db"` and create the `champion` alias yourself.

### `models:/CreditDefaultBestModel@champion` not found

Training and retraining always load the champion. If the registry has no champion alias, the run fails before training.

- Bootstrap the first model manually, or
- set the alias on an existing registered version:

```bash
python - <<'PY'
from mlflow import MlflowClient
client = MlflowClient()
client.set_registered_model_alias("CreditDefaultBestModel", "champion", "<version>")
PY
```

### DVC remote authentication failed

```bash
dvc remote modify --local dagshub auth basic
dvc remote modify --local dagshub user "<username>"
dvc remote modify --local dagshub password "<token>"
```

Also verify that the token has access to the DagsHub repository.

### `model.pkl` missing when starting the API or building Docker

The API reports `"model_loaded": false`. Generate the production artifact with the training pipeline or download the champion:

```bash
# Option A: train and then promote manually
python src/train.py

# Option B: download the current champion
python - <<'PY'
import joblib
import mlflow.sklearn

model = mlflow.sklearn.load_model("models:/CreditDefaultBestModel@champion")
joblib.dump(model, "model.pkl", compress=3)
print("model.pkl written")
PY
```

CI creates both `model.pkl` and `model_version.txt` automatically before building the image.

### Monitoring says `INSUFFICIENT_DATA`

The batch requires 50 new prediction logs since the checkpoint. Options:

- Use the API and `scripts/generate_simulated_predictions.py` to create 50 logs.
- Use `src/generate_test_batch.py` to insert 43 synthetic logs (update its expected champion version first).
- Reset or advance the `monitoring_state` row deliberately if you are testing.

### Database errors

- Confirm `DATABASE_URL` is set and uses `sslmode=require`.
- Confirm `prediction_logs` and `monitoring_state` exist with the columns listed above.
- Confirm the `monitoring_state` table contains exactly the row `id = 1`.
- Run `/db-check` on the API for a quick connectivity and row-count check.

### Airflow DAG does not appear

- Set `AIRFLOW__CORE__DAGS_FOLDER` to the repository's `dags/` directory.
- Confirm `AIRFLOW_HOME` points to the intended local Airflow home.
- Check that `dags/credit_default_pipeline.py` imports successfully under Airflow 3.x.
- Check that `ml-venv/bin/python` exists or edit `ml_python` in the DAG.
- Check that `.env` exists in the repository root.

### Airflow task fails at the threshold step

`check_batch_threshold.py` needs `DATABASE_URL` and a valid `monitoring_state` row. Run the script manually first; its first output line is the JSON the DAG parses.

### Quality gate failed

This is expected when a candidate is worse than the champion or below ROC-AUC `0.70`. No registration or promotion occurs. Inspect the MLflow run metrics and compare the candidate with the champion.

### scikit-learn version warnings

Both environments, CI, and the Docker image pin scikit-learn `1.9.0`. Loading a model pickled by a different version can fail or warn. Reinstall the pinned version:

```bash
pip install "scikit-learn==1.9.0"
```

### Docker image is large or Vercel deployment fails

The model is about 20 MB and `requirements.txt` includes MLflow and Evidently. CI sets `VERCEL_SUPPORT_LARGE_FUNCTIONS=1`. If the function bundle grows further, split runtime dependencies from training dependencies or host the model externally.

---

## Implementation Notes

These are current-state observations useful for future maintenance:

1. **`src/api.py` contains two module bodies.** An earlier block (lines ~1–260) defines configuration, model loading, `/`, `/health`, `/db-check`, and a first `save_prediction_log`. A second full implementation immediately follows and redefines the same objects and routes, adding `/predict`. Python uses the later function definitions, while FastAPI keeps the first registered handlers for duplicate paths (`/`, `/health`, `/db-check`). Behavior is currently consistent, but the file should be deduplicated to avoid subtle routing or logging differences.
2. **The old README described simulated drift and warning-triggered retraining.** The current implementation monitors real Supabase prediction logs and only retrains on `CRITICAL`.
3. **`src/generate_test_batch.py` hardcodes champion version `21`.** Update `EXPECTED_CHAMPION_VERSION` before using it with another champion.
4. **`test_candidate_model.py` hardcodes registry URI version `54`.** Treat it as a manual smoke-test template rather than a current test.
5. **`pyproject.toml` requires Python `>=3.12,<3.13`, while the Docker image uses Python 3.11.** The image does not install from `pyproject.toml`, so this does not break Docker, but the mismatch should be reconciled if the build moves to `pyproject`.
6. **`requirements.txt` is not fully pinned.** Only scikit-learn is pinned; CI also checks scikit-learn `1.9.0` explicitly. Pin the rest for reproducible images if needed.
7. **PRs from forks skip DVC credential setup and `dvc pull`.** Because the tests read the real dataset, those PRs need the data present through another mechanism (or a sample dataset) to pass the test job.
8. **`weekly-monitoring.yml` is manual only.** Its name suggests a schedule, but it has no `schedule:` trigger.
9. **`airflow/airflow.cfg` points to a nonexistent `airflow/dags` folder.** Set `AIRFLOW__CORE__DAGS_FOLDER` to the repository `dags/` directory.
10. **`reports/` is generated and ignored by Git.** The DVC `monitor` stage records `reports/monitoring_status.json` as an uncached metric, so the file must be generated locally or in CI.
11. **No `.env.example` is present.** Adding one with placeholder keys would make onboarding safer.

---

## Security Notes

- `.env`, `.env.local`, `.dvc/config.local`, model artifacts, reports, and runtime databases are ignored by Git. Keep it that way.
- The Supabase database URL and service keys grant write access; treat them as production secrets.
- The API has no authentication or rate limiting. It is suitable for a course/demo deployment, not for public production traffic without an API gateway, auth, and abuse protection.
- The frontend is same-origin, so no CORS middleware is configured. Add explicit CORS rules only if the UI is hosted separately.
- The Docker image does not contain secrets; inject `DATABASE_URL` at runtime.
- Rotate DagsHub, Docker Hub, Vercel, and Supabase credentials if they are ever exposed in logs, screenshots, or commits.
- `model.pkl` is loaded with `joblib`, which executes pickle code. Only load artifacts produced by trusted training runs.
