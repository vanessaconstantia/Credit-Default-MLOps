from pathlib import Path

import pandas as pd

from src.model import (
    build_logistic_regression,
    build_random_forest,
)
from src.preprocess import prepare_data


DATA_PATH = Path("data/UCI_Credit_Card.csv")


def load_sample_data():
    df = pd.read_csv(DATA_PATH)

    # Ambil data dari dataset asli.
    # Pastikan kedua kelas target tersedia.
    non_default = df[
        df["default.payment.next.month"] == 0
    ].head(50)

    default = df[
        df["default.payment.next.month"] == 1
    ].head(50)

    return pd.concat(
        [non_default, default],
        ignore_index=True,
    )


def prepare_model_data():
    df = load_sample_data()

    # Menggunakan preprocessing yang sama
    # dengan pipeline project.
    X, y = prepare_data(df)

    categorical_features = [
        "SEX",
        "EDUCATION",
        "MARRIAGE",
    ]

    numerical_features = [
        column
        for column in X.columns
        if column not in categorical_features
    ]

    return X, y, numerical_features


def test_logistic_regression_can_fit():
    X, y, numerical_features = prepare_model_data()

    model = build_logistic_regression(numerical_features)

    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == len(y)


def test_random_forest_can_fit():
    X, y, numerical_features = prepare_model_data()

    model = build_random_forest(numerical_features)

    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == len(y)


def test_predictions_are_binary():
    X, y, numerical_features = prepare_model_data()

    models = [
        build_logistic_regression(numerical_features),
        build_random_forest(numerical_features),
    ]

    for model in models:
        model.fit(X, y)

        predictions = model.predict(X)

        assert set(predictions).issubset({0, 1})