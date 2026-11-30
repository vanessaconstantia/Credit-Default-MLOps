from pathlib import Path

import pandas as pd

from src.preprocess import clean_data, feature_engineering


DATA_PATH = Path("data/UCI_Credit_Card.csv")


def load_data():
    return pd.read_csv(DATA_PATH)


def test_cleaning_normalizes_codes_and_target():
    df = load_data()

    result = clean_data(df)

    # PAY_0 diubah menjadi PAY_1
    assert "PAY_1" in result.columns
    assert "PAY_0" not in result.columns

    # Target diubah menjadi default
    assert "default" in result.columns
    assert "default.payment.next.month" not in result.columns

    # Normalisasi kategori
    assert not result["EDUCATION"].isin([0, 5, 6]).any()
    assert not result["MARRIAGE"].isin([0]).any()


def test_duplicate_removal():
    df = load_data().head(10).copy()

    # Buat satu duplicate.
    # ID dibuat berbeda karena ID tidak digunakan
    # untuk menentukan duplicate.
    duplicate = df.iloc[[0]].copy()
    duplicate["ID"] = duplicate["ID"] + 999999

    test_df = pd.concat(
        [df, duplicate],
        ignore_index=True,
    )

    # 10 data asli + 1 duplicate
    assert len(test_df) == 11

    result = clean_data(test_df)

    # Duplicate harus dihapus
    assert len(result) == 10


def test_feature_engineering_creates_expected_features():
    df = load_data()

    cleaned = clean_data(df)
    result = feature_engineering(cleaned)

    expected_features = [
        "PAY_AVG",
        "PAY_DELAY_COUNT",
        "AVG_BILL",
        "AVG_PAYMENT",
        "AVG_UTILIZATION",
    ]

    for feature in expected_features:
        assert feature in result.columns

    # Feature engineering tidak boleh menghasilkan NaN
    assert result[expected_features].notna().all().all()