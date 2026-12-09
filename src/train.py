
from pathlib import Path
import os
import joblib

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

CANDIDATE_MODEL_PATH = Path("candidate_model.pkl")
CANDIDATE_VERSION_PATH = Path("candidate_model_version.txt")

EXPERIMENT_NAME = "Credit Default Prediction"
REGISTERED_MODEL_NAME = "CreditDefaultBestModel"

QUALITY_GATE_ROC_AUC = 0.70

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "https://dagshub.com/vanessaconstantia/Credit-Default-MLOps.mlflow",
)

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_registry_uri(MLFLOW_TRACKING_URI)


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

    print("\n========================================")
    print("       CREDIT DEFAULT MODEL TRAINING")
    print("========================================")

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
        col
        for col in X_train.columns
        if col not in categorical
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
    # MLflow Experiment
    # =========================

    mlflow.set_experiment(EXPERIMENT_NAME)

    results = []
    model_infos = {}

    # =========================
    # Train and log models
    # =========================

    for name, model in models.items():

        with mlflow.start_run(run_name=name):

            print(f"\nTraining: {name}")

            model.fit(X_train, y_train)

            metrics = evaluate(
                model,
                X_test,
                y_test,
            )

            # Log parameters
            mlflow.log_param("model", name)
            mlflow.log_param("test_size", 0.20)
            mlflow.log_param("random_state", 42)

            if name == "Logistic Regression":
                mlflow.log_param("max_iter", 1000)
            else:
                mlflow.log_param("n_estimators", 200)

            # Log metrics
            mlflow.log_metrics(metrics)

            # Log model
            model_info = mlflow.sklearn.log_model(
                model,
                name="model",
                serialization_format="cloudpickle",
            )

            model_infos[name] = model_info

            results.append({
                "name": name,
                **metrics,
            })

            print(
                f"{name}: "
                f"ROC-AUC={metrics['roc_auc']:.4f}, "
                f"F1={metrics['f1_score']:.4f}"
            )

    # =========================
    # Model Comparison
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

    print(f"\nBest candidate: {best['name']}")

    # =========================
    # Load Production Champion
    # =========================

    print("\nLoading production champion...")

    champion_model = mlflow.sklearn.load_model(
        f"models:/{REGISTERED_MODEL_NAME}@champion"
    )

    champion_metrics = evaluate(
        champion_model,
        X_test,
        y_test,
    )

    champion_roc_auc = champion_metrics["roc_auc"]
    candidate_roc_auc = best["roc_auc"]

    print(
        f"Champion ROC-AUC: {champion_roc_auc:.4f}"
    )

    print(
        f"Candidate ROC-AUC: {candidate_roc_auc:.4f}"
    )

    # =========================
    # Quality Gate
    # =========================

    minimum_roc_auc = max(
        QUALITY_GATE_ROC_AUC,
        champion_roc_auc,
    )

    if candidate_roc_auc < minimum_roc_auc:

        print("\nQUALITY GATE FAILED")

        print(
            f"Candidate ROC-AUC {candidate_roc_auc:.4f} "
            f"< required {minimum_roc_auc:.4f}"
        )

        print("Production champion will be retained.")

        raise RuntimeError(
            "Candidate failed champion quality gate."
        )

    print("\nQUALITY GATE PASSED")

    # =========================
    # Get Best Candidate
    # =========================

    best_model = models[best["name"]]
    best_model_info = model_infos[best["name"]]

    # =========================
    # Save Candidate Artifact
    # =========================

    joblib.dump(
        best_model,
        CANDIDATE_MODEL_PATH,
        compress=3,
    )

    print(
        f"\nSaved candidate model: {CANDIDATE_MODEL_PATH}"
    )

    print(
        f"Candidate size: "
        f"{CANDIDATE_MODEL_PATH.stat().st_size / (1024 ** 2):.2f} MB"
    )

    # =========================
    # Register Candidate
    # =========================

    model_uri = f"models:/{best_model_info.model_id}"

    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=REGISTERED_MODEL_NAME,
    )

    # =========================
    # Save Candidate Version
    # =========================

    registered_version = str(
        registered_model.version
    )

    CANDIDATE_VERSION_PATH.write_text(
        registered_version
    )

    # =========================
    # Output
    # =========================

    print("\n========================================")
    print("       TRAINING COMPLETED")
    print("========================================")

    print(f"Selected model: {best['name']}")
    print(f"Champion ROC-AUC: {champion_roc_auc:.4f}")
    print(f"Candidate ROC-AUC: {candidate_roc_auc:.4f}")

    print(
        f"Registered model: {registered_model.name}"
    )

    print(
        f"Registered version: {registered_version}"
    )

    print(
        f"Candidate artifact: {CANDIDATE_MODEL_PATH}"
    )

    print("\nProduction champion alias was NOT changed.")

    print("========================================")


if __name__ == "__main__":
    main()
