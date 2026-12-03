from pathlib import Path
import os
import joblib
import dagshub

import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from model import build_logistic_regression, build_random_forest
from preprocess import prepare_data


# =========================
# Configuration
# =========================

DATA_PATH = Path("data/UCI_Credit_Card.csv")
EXPERIMENT_NAME = "Credit Default Prediction"
QUALITY_GATE_ROC_AUC = 0.70

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "https://dagshub.com/vanessaconstantia/Credit-Default-MLOps.mlflow",
)

REGISTERED_MODEL_NAME = "CreditDefaultBestModel"


# =========================
# Evaluation
# =========================

def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test,
            y_pred,
            zero_division=0,
        ),
        "recall": recall_score(
            y_test,
            y_pred,
            zero_division=0,
        ),
        "f1_score": f1_score(
            y_test,
            y_pred,
            zero_division=0,
        ),
        "roc_auc": roc_auc_score(
            y_test,
            y_prob,
        ),
    }


# =========================
# Main
# =========================

def main():

    # =========================
    # Check dataset
    # =========================

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {DATA_PATH}"
        )

    # =========================
    # Load data
    # =========================

    df = pd.read_csv(DATA_PATH)

    X, y = prepare_data(df)

    # =========================
    # Train / Test Split
    # =========================

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # =========================
    # Feature types
    # =========================

    categorical = [
        "SEX",
        "EDUCATION",
        "MARRIAGE",
    ]

    numerical = [
        c
        for c in X_train.columns
        if c not in categorical
    ]

    # =========================
    # Models
    # =========================

    models = {
        "Logistic Regression": build_logistic_regression(
            numerical
        ),
        "Random Forest": build_random_forest(
            numerical
        ),
    }

    # =========================
    # MLflow → DagsHub
    # =========================

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    dagshub.init(
    repo_owner="vanessaconstantia",
    repo_name="Credit-Default-MLOps",
    mlflow=True
    )

    mlflow.set_experiment(EXPERIMENT_NAME)

    results = []
    model_infos = {}

    # =========================
    # Train and log models
    # =========================

    for name, model in models.items():

        with mlflow.start_run(run_name=name) as run:

            print(f"\nTraining: {name}")

            model.fit(
                X_train,
                y_train,
            )

            metrics = evaluate(
                model,
                X_test,
                y_test,
            )

            # -------------------------
            # Log parameters
            # -------------------------

            mlflow.log_param(
                "model",
                name,
            )

            mlflow.log_param(
                "test_size",
                0.20,
            )

            mlflow.log_param(
                "random_state",
                42,
            )

            if name == "Logistic Regression":

                mlflow.log_param(
                    "max_iter",
                    1000,
                )

            else:

                mlflow.log_param(
                    "n_estimators",
                    200,
                )

            # -------------------------
            # Log metrics
            # -------------------------

            mlflow.log_metrics(metrics)

            # -------------------------
            # Log model
            # MLflow 3.x
            # -------------------------

            model_info = mlflow.sklearn.log_model(
                model,
                name="model",
                serialization_format="cloudpickle",
            )

            model_infos[name] = model_info

            results.append(
                {
                    "name": name,
                    "run_id": run.info.run_id,
                    **metrics,
                }
            )

            print(
                f"{name}: "
                f"ROC-AUC={metrics['roc_auc']:.4f}, "
                f"F1={metrics['f1_score']:.4f}"
            )

    # =========================
    # Model comparison
    # =========================

    best = max(
        results,
        key=lambda row: row["roc_auc"],
    )

    print("\nModel comparison:")

    for row in results:

        print(
            f"{row['name']}: "
            f"ROC-AUC={row['roc_auc']:.4f}, "
            f"F1={row['f1_score']:.4f}"
        )

    print(
        f"\nBest model: {best['name']}"
    )

    print(
        f"Best ROC-AUC: {best['roc_auc']:.4f}"
    )

    # =========================
    # Quality Gate
    # =========================

    if best["roc_auc"] < QUALITY_GATE_ROC_AUC:

        print(
            f"Quality Gate FAILED: "
            f"ROC-AUC {best['roc_auc']:.4f} "
            f"< {QUALITY_GATE_ROC_AUC:.2f}"
        )

        raise RuntimeError(
            "Model failed quality gate."
        )

    print(
        f"Quality Gate PASSED: "
        f"ROC-AUC {best['roc_auc']:.4f} "
        f">= {QUALITY_GATE_ROC_AUC:.2f}"
    )

    # =========================
    # Get best model
    # =========================

    best_model = models[best["name"]]

    best_model_info = model_infos[
        best["name"]
    ]

    # =========================
    # Save local deployment model
    # =========================

    joblib.dump(
        best_model,
        "model.pkl",
    )

    print(
        "\nSaved best model locally: model.pkl"
    )

    # =========================
    # Register best model
    # =========================

    # MLflow 3.x:
    # use model_id instead of runs:/ URI

    model_uri = (
        f"models:/{best_model_info.model_id}"
    )

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
    )

    # =========================
    # Save registered version
    # =========================

    registered_version = str(
        registered_model.version
    )

    Path("model_version.txt").write_text(
        registered_version
    )

    # =========================
    # Output
    # =========================

    print(
        "\n========================================"
    )

    print(
        f"Registered model: "
        f"{registered_model.name}"
    )

    print(
        f"Registered version: "
        f"{registered_version}"
    )

    print(
        f"Model ID: "
        f"{best_model_info.model_id}"
    )

    print(
        "Saved model version to: "
        "model_version.txt"
    )

    print(
        "========================================"
    )


if __name__ == "__main__":
    main()