import numpy as np
import pandas as pd

PAY_COLS = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLS = [
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
]
PAYMENT_COLS = [
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same cleaning logic used in the current notebook."""
    df = df.copy()

    df = df.rename(
        columns={
            "PAY_0": "PAY_1",
            "default.payment.next.month": "default",
            "default payment next month": "default",
        }
    )

    df = df.drop_duplicates(subset=df.columns.drop("ID"))
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Create the five engineered features used in the notebook."""
    df = df.copy()

    df["PAY_AVG"] = df[PAY_COLS].mean(axis=1)
    df["PAY_DELAY_COUNT"] = (df[PAY_COLS] > 0).sum(axis=1)
    df["AVG_BILL"] = df[BILL_COLS].mean(axis=1)
    df["AVG_PAYMENT"] = df[PAYMENT_COLS].mean(axis=1)
    df["AVG_UTILIZATION"] = (
        df["AVG_BILL"] / df["LIMIT_BAL"].replace(0, np.nan)
    )
    df["AVG_UTILIZATION"] = (
        df["AVG_UTILIZATION"]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )
    return df


def prepare_data(df: pd.DataFrame):
    """Clean, engineer features, and return X/y."""
    df = feature_engineering(clean_data(df))
    y = df["default"]
    X = df.drop(columns=["default", "ID"])
    return X, y
