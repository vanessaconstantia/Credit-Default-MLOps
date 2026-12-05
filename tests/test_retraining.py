
import numpy as np
from src.retraining import evaluate


class DummyModel:
    def predict(self, X):
        return np.array([0, 1, 0, 1])

    def predict_proba(self, X):
        return np.array([
            [0.9, 0.1],
            [0.2, 0.8],
            [0.7, 0.3],
            [0.1, 0.9],
        ])


def test_evaluate_returns_expected_metrics():
    model = DummyModel()
    X_test = [1, 2, 3, 4]
    y_test = [0, 1, 0, 1]

    metrics = evaluate(model, X_test, y_test)

    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["roc_auc"] == 1.0
