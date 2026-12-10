
from pathlib import Path
from datetime import datetime, timezone
import os
import json
import tempfile

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

try:
    from .model import build_logistic_regression, build_random_forest
    from .preprocess import prepare_data
except ImportError:
    from model import build_logistic_regression, build_random_forest
    from preprocess import prepare_data


# =========================
# Configuration
# =========================

DATA_PATH = Path("data/UCI_Credit_Card.csv")

CANDIDATE_MODEL_PATH = Path("candidate_model.pkl")
CANDIDATE_VERSION_PATH = Path("candidate_model_version.txt")

RETRAINING_STATUS_PATH = Path("reports/retraining_status.json")

EXPERIMENT_NAME = "Credit Default Prediction"
REGISTERED_MODEL_NAME = "CreditDefaultBestModel"

QUALITY_GATE_ROC_AUC = 0.70

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "https://dagshub.com/vanessaconstantia/Credit-Default-MLOps.mlflow",
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_registry_uri(MLFLOW_TRACKING_URI)

client = MlflowClient()


# =========================
# Retraining Status
# =========================

def save_retraining_status(status, message, details=None):

    RETRAINING_STATUS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result = {
        "status": status,
        "message": message,
        "details": details or {},
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }

    with open(RETRAINING_STATUS_PATH, "w") as file:
        json.dump(result, file, indent=4)

    print(f"Retraining status saved: {status}")


# =========================
# Evaluation
# =========================

def evaluate(model, X_test, y_test):

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }


# =========================
# Save Candidate Atomically
# =========================

def save_candidate(model, version):

    CANDIDATE_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.NamedTemporaryFile(
        dir=CANDIDATE_MODEL_PATH.parent,
        suffix=".pkl",
        delete=False,
    ) as temp_file:
        temp_path = Path(temp_file.name)

    try:
        joblib.dump(model, temp_path, compress=3)
        temp_path.replace(CANDIDATE_MODEL_PATH)

    finally:
        if temp_path.exists():
            temp_path.unlink()

    version_temp_path = CANDIDATE_VERSION_PATH.with_suffix(".tmp")

    try:
        version_temp_path.write_text(str(version))
        version_temp_path.replace(CANDIDATE_VERSION_PATH)

    finally:
        if version_temp_path.exists():
            version_temp_path.unlink()


# =========================
# Retraining
# =========================

def main():

    print("\n===================================")
    print("       CONDITIONAL RETRAINING")
    print("===================================")

    save_retraining_status(
        "RUNNING",
        "Model retraining process has started.",
    )

    # Check dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    # Load current champion from MLflow
    print("\nLoading production champion from MLflow...")

    champion_registry_version = (
        client.get_model_version_by_alias(
            REGISTERED_MODEL_NAME,
            "champion",
        )
    )

    champion_version = str(champion_registry_version.version)

    champion_model = mlflow.sklearn.load_model(
        f"models:/{REGISTERED_MODEL_NAME}@champion"
    )

    print(f"Champion version: {champion_version}")

    # Load labeled training dataset
    print("\nLoading labeled dataset...")

    df = pd.read_csv(DATA_PATH)

    if (
        "default.payment.next.month" not in df.columns
        and "default" not in df.columns
    ):
        raise ValueError(
            "Dataset must contain actual target labels."
        )

    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Evaluate champion
    print("\nEvaluating champion...")

    champion_metrics = evaluate(
        champion_model,
        X_test,
        y_test,
    )

    print(
        f"Champion ROC-AUC: "
        f"{champion_metrics['roc_auc']:.4f}"
    )

    print(
        f"Champion F1-score: "
        f"{champion_metrics['f1_score']:.4f}"
    )

    # Identify feature types
    categorical = [
        "SEX",
        "EDUCATION",
        "MARRIAGE",
    ]

    numerical = [
        col for col in X_train.columns
        if col not in categorical
    ]

    # Build candidate models
    models = {
        "Logistic Regression": build_logistic_regression(
            numerical
        ),
        "Random Forest": build_random_forest(
            numerical
        ),
    }

    mlflow.set_experiment(EXPERIMENT_NAME)

    results = []
    model_infos = {}

    # Train and evaluate candidates
    for name, model in models.items():

        print(f"\nTraining candidate: {name}")

        with mlflow.start_run(
            run_name=f"Conditional Retraining - {name}"
        ) as run:

            model.fit(X_train, y_train)

            metrics = evaluate(
                model,
                X_test,
                y_test,
            )

            mlflow.log_param("model", name)
            mlflow.log_param("retraining", True)
            mlflow.log_param("test_size", 0.20)
            mlflow.log_param("random_state", 42)
            mlflow.log_param(
                "champion_version",
                champion_version,
            )

            mlflow.log_metrics(metrics)

            mlflow.log_metrics({
                f"champion_{key}": value
                for key, value in champion_metrics.items()
            })

            mlflow.log_metric(
                "roc_auc_delta",
                metrics["roc_auc"] - champion_metrics["roc_auc"],
            )

            mlflow.log_metric(
                "f1_delta",
                metrics["f1_score"] - champion_metrics["f1_score"],
            )

            model_info = mlflow.sklearn.log_model(
                model,
                name="model",
                serialization_format="cloudpickle",
            )

            model_infos[name] = model_info

            results.append({
                "name": name,
                "run_id": run.info.run_id,
                **metrics,
            })

            print(
                f"{name}: "
                f"ROC-AUC={metrics['roc_auc']:.4f}, "
                f"F1={metrics['f1_score']:.4f}"
            )

    # Select best candidate
    best = max(
        results,
        key=lambda row: row["roc_auc"],
    )

    print("\n========== MODEL COMPARISON ==========")

    print(
        f"Champion ROC-AUC: "
        f"{champion_metrics['roc_auc']:.4f}"
    )

    print(
        f"Candidate ROC-AUC: {best['roc_auc']:.4f}"
    )

    print(
        f"Champion F1: "
        f"{champion_metrics['f1_score']:.4f}"
    )

    print(
        f"Candidate F1: {best['f1_score']:.4f}"
    )

    # Quality gate
    minimum_roc_auc = max(
        QUALITY_GATE_ROC_AUC,
        champion_metrics["roc_auc"],
    )

    print("\n========== QUALITY GATE ==========")
    print(f"Minimum required ROC-AUC: {minimum_roc_auc:.4f}")
    print(f"Candidate ROC-AUC: {best['roc_auc']:.4f}")

    if best["roc_auc"] < minimum_roc_auc:

        print("\nQUALITY GATE FAILED")
        print("Candidate will not be registered.")
        print("Production champion remains unchanged.")
        print("Existing candidate artifacts remain unchanged.")

        save_retraining_status(
            "QUALITY_GATE_FAILED",
            "Candidate did not meet the ROC-AUC quality gate.",
            {
                "champion_version": champion_version,
                "champion_roc_auc": champion_metrics["roc_auc"],
                "candidate_model": best["name"],
                "candidate_roc_auc": best["roc_auc"],
                "minimum_required_roc_auc": minimum_roc_auc,
            },
        )

        return

    print("\nQUALITY GATE PASSED")

    # Register candidate in MLflow
    print("\nRegistering candidate model...")

    best_model_info = model_infos[best["name"]]

    registered_model = mlflow.register_model(
        model_uri=f"models:/{best_model_info.model_id}",
        name=REGISTERED_MODEL_NAME,
    )

    # Save candidate locally, not production model
    best_model = next(
        model for name, model in models.items()
        if name == best["name"]
    )

    save_candidate(
        best_model,
        registered_model.version,
    )

    # Save successful registration status
    save_retraining_status(
        "REGISTERED",
        "Candidate successfully registered in MLflow.",
        {
            "selected_model": best["name"],
            "champion_version": champion_version,
            "candidate_version": str(registered_model.version),
            "candidate_roc_auc": best["roc_auc"],
            "candidate_f1_score": best["f1_score"],
            "production_champion_changed": False,
        },
    )

    print("\n===================================")
    print("       RETRAINING COMPLETED")
    print("===================================")

    print(f"Selected model: {best['name']}")
    print(f"Champion version: {champion_version}")
    print(f"Candidate ROC-AUC: {best['roc_auc']:.4f}")
    print(f"Candidate F1: {best['f1_score']:.4f}")
    print(f"Registered model: {registered_model.name}")
    print(f"Registered version: {registered_model.version}")

    print(f"Saved candidate: {CANDIDATE_MODEL_PATH}")
    print(f"Saved candidate version: {CANDIDATE_VERSION_PATH}")

    print("\nProduction model and champion alias were NOT changed.")

    print("===================================")


if __name__ == "__main__":
    main()
