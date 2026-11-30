from pathlib import Path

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


DATA_PATH = Path("data/UCI_Credit_Card.csv")
EXPERIMENT_NAME = "Credit Default Prediction"
QUALITY_GATE_ROC_AUC = 0.70


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1_score": f1_score(y_test, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    categorical = ["SEX", "EDUCATION", "MARRIAGE"]
    numerical = [c for c in X_train.columns if c not in categorical]

    models = {
        "Logistic Regression": build_logistic_regression(numerical),
        "Random Forest": build_random_forest(numerical),
    }

    mlflow.set_experiment(EXPERIMENT_NAME)
    results = []

    for name, model in models.items():
        with mlflow.start_run(run_name=name) as run:
            model.fit(X_train, y_train)
            metrics = evaluate(model, X_test, y_test)

            mlflow.log_param("model", name)
            mlflow.log_param("test_size", 0.20)
            mlflow.log_param("random_state", 42)
            if name == "Logistic Regression":
                mlflow.log_param("max_iter", 1000)
            else:
                mlflow.log_param("n_estimators", 200)

            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(
                model,
                name="model",
                serialization_format="cloudpickle",
            )

            results.append({"name": name, "run_id": run.info.run_id, **metrics})

    best = max(results, key=lambda row: row["roc_auc"])

    print("Model comparison:")
    for row in results:
        print(
            f"{row['name']}: ROC-AUC={row['roc_auc']:.4f}, "
            f"F1={row['f1_score']:.4f}"
        )

    print(f"Best model: {best['name']}")
    print(f"Best ROC-AUC: {best['roc_auc']:.4f}")

    if best["roc_auc"] < QUALITY_GATE_ROC_AUC:
        raise RuntimeError(
            f"Quality Gate FAILED: ROC-AUC {best['roc_auc']:.4f} "
            f"< {QUALITY_GATE_ROC_AUC:.2f}"
        )

    print(
        f"Quality Gate PASSED: ROC-AUC {best['roc_auc']:.4f} "
        f">= {QUALITY_GATE_ROC_AUC:.2f}"
    )


if __name__ == "__main__":
    main()
