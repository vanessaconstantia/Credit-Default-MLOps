from pathlib import Path
import os
import joblib
import tempfile

import mlflow
import mlflow.sklearn
import pandas as pd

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
except ImportError:  # Running as a script: python src/retraining.py
    from model import build_logistic_regression, build_random_forest
    from preprocess import prepare_data


# =========================
# Configuration
# =========================

DATA_PATH = Path("data/UCI_Credit_Card.csv")
MODEL_PATH = Path("model.pkl")
VERSION_PATH = Path("model_version.txt")

EXPERIMENT_NAME = "Credit Default Prediction"
REGISTERED_MODEL_NAME = "CreditDefaultBestModel"

QUALITY_GATE_ROC_AUC = 0.70

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "https://dagshub.com/vanessaconstantia/Credit-Default-MLOps.mlflow",
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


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
# Retraining
# =========================

def main():

    print("\n===================================")
    print("       MODEL RETRAINING")
    print("===================================")

    # Check dataset
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    # Load labeled dataset
    print("\nLoading labeled dataset...")

    df = pd.read_csv(DATA_PATH)

    if (
        "default.payment.next.month" not in df.columns
        and "default" not in df.columns
    ):
        raise ValueError(
            "Dataset must contain the actual target labels."
        )

    X, y = prepare_data(df)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Feature types
    categorical = [
        "SEX",
        "EDUCATION",
        "MARRIAGE",
    ]

    numerical = [
        col for col in X_train.columns
        if col not in categorical
    ]

    # Models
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

    # Train and evaluate
    for name, model in models.items():

        print(f"\nRetraining: {name}")

        with mlflow.start_run(run_name=f"Retraining - {name}") as run:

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

            mlflow.log_metrics(metrics)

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

    # Select best model
    best = max(
        results,
        key=lambda row: row["roc_auc"],
    )

    print("\nBest candidate:", best["name"])
    print(f"ROC-AUC: {best['roc_auc']:.4f}")

    # =========================
    # Quality Gate
    # =========================

    if best["roc_auc"] < QUALITY_GATE_ROC_AUC:

        print("\nQUALITY GATE FAILED")
        print(
            "Existing model will be retained."
        )

        return

    print("\nQUALITY GATE PASSED")

    # =========================
    # Register candidate
    # =========================

    best_model_info = model_infos[best["name"]]

    model_uri = f"models:/{best_model_info.model_id}"

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
    )

    # =========================
    # Replace local model
    # Only after successful registration
    # =========================

    best_model = models[best["name"]]

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tempfile.NamedTemporaryFile(
        dir=MODEL_PATH.parent,
        suffix=".pkl",
        delete=False,
    ) as temp_file:

        temp_path = Path(temp_file.name)

    try:
        joblib.dump(best_model, temp_path)
        temp_path.replace(MODEL_PATH)

    finally:
        if temp_path.exists():
            temp_path.unlink()

    VERSION_PATH.write_text(
        str(registered_model.version)
    )

    print("\n===================================")
    print("       RETRAINING COMPLETED")
    print("===================================")

    print(f"Selected model: {best['name']}")
    print(f"ROC-AUC: {best['roc_auc']:.4f}")
    print(f"Registered model: {registered_model.name}")
    print(f"Registered version: {registered_model.version}")
    print(f"Updated local model: {MODEL_PATH}")

    print("===================================")


if __name__ == "__main__":
    main()
