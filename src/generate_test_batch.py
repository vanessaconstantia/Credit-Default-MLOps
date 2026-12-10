
import os
import numpy as np
import pandas as pd
import psycopg
import mlflow
import mlflow.sklearn

from psycopg.types.json import Jsonb
from mlflow import MlflowClient

from preprocess import clean_data, feature_engineering


# ==========================================
# CONFIGURATION
# ==========================================

MODEL_NAME = "CreditDefaultBestModel"
EXPECTED_CHAMPION_VERSION = "21"

TEST_MODEL_VERSION = "TEST_AIRFLOW"
N_RECORDS = 43

RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)


# ==========================================
# GENERATE SYNTHETIC INPUT
# ==========================================

def generate_input():

    return {
        "LIMIT_BAL": int(rng.choice([
            50000,
            100000,
            150000,
            200000,
            300000,
            400000,
            500000
        ])),

        "AGE": int(rng.integers(21, 70)),

        "SEX": int(rng.choice([1, 2])),

        "EDUCATION": int(rng.choice([1, 2, 3, 4])),

        "MARRIAGE": int(rng.choice([1, 2, 3])),

        "PAY_1": int(rng.choice([-2, -1, 0, 1, 2, 3, 4, 5])),
        "PAY_2": int(rng.choice([-2, -1, 0, 1, 2, 3, 4, 5])),
        "PAY_3": int(rng.choice([-2, -1, 0, 1, 2, 3, 4, 5])),
        "PAY_4": int(rng.choice([-2, -1, 0, 1, 2, 3, 4, 5])),
        "PAY_5": int(rng.choice([-2, -1, 0, 1, 2, 3, 4, 5])),
        "PAY_6": int(rng.choice([-2, -1, 0, 1, 2, 3, 4, 5])),

        "BILL_AMT1": float(rng.uniform(0, 250000)),
        "BILL_AMT2": float(rng.uniform(0, 250000)),
        "BILL_AMT3": float(rng.uniform(0, 250000)),
        "BILL_AMT4": float(rng.uniform(0, 250000)),
        "BILL_AMT5": float(rng.uniform(0, 250000)),
        "BILL_AMT6": float(rng.uniform(0, 250000)),

        "PAY_AMT1": float(rng.uniform(0, 100000)),
        "PAY_AMT2": float(rng.uniform(0, 100000)),
        "PAY_AMT3": float(rng.uniform(0, 100000)),
        "PAY_AMT4": float(rng.uniform(0, 100000)),
        "PAY_AMT5": float(rng.uniform(0, 100000)),
        "PAY_AMT6": float(rng.uniform(0, 100000)),
    }


# ==========================================
# VERIFY PRODUCTION CHAMPION
# ==========================================

def load_champion_model():

    tracking_uri = os.environ["MLFLOW_TRACKING_URI"]

    client = MlflowClient(
        tracking_uri=tracking_uri
    )

    champion = client.get_model_version_by_alias(
        MODEL_NAME,
        "champion"
    )

    if str(champion.version) != EXPECTED_CHAMPION_VERSION:

        raise RuntimeError(
            f"Expected champion version "
            f"{EXPECTED_CHAMPION_VERSION}, "
            f"but found version {champion.version}. "
            "Aborting synthetic data generation."
        )

    print(
        f"Verified production champion: "
        f"v{champion.version}"
    )

    model_uri = (
        f"models:/{MODEL_NAME}@champion"
    )

    model = mlflow.sklearn.load_model(
        model_uri
    )

    return model, str(champion.version)


# ==========================================
# GENERATE PREDICTIONS
# ==========================================

def generate_predictions(model):

    records = [
        generate_input()
        for _ in range(N_RECORDS)
    ]

    raw_df = pd.DataFrame(records)

    processed_df = clean_data(raw_df)

    processed_df = feature_engineering(
        processed_df
    )

    predictions = model.predict(
        processed_df
    )

    probabilities = model.predict_proba(
        processed_df
    )[:, 1]

    rows = []

    for features, prediction, probability in zip(
        records,
        predictions,
        probabilities
    ):

        probability = float(probability)

        if probability >= 0.60:

            risk = "High Risk"

        elif probability >= 0.30:

            risk = "Medium Risk"

        else:

            risk = "Low Risk"

        rows.append({

            "input_features": features,

            "prediction": int(prediction),

            "probability_default": probability,

            "risk": risk,

            "model_version": TEST_MODEL_VERSION

        })

    return rows


# ==========================================
# SAVE SYNTHETIC RECORDS TO SUPABASE
# ==========================================

def save_synthetic_records(rows):

    database_url = os.environ["DATABASE_URL"]

    insert_query = """
        INSERT INTO public.prediction_logs (
            input_features,
            prediction,
            probability_default,
            risk,
            model_version
        )
        VALUES (%s, %s, %s, %s, %s)
    """

    with psycopg.connect(
        database_url,
        connect_timeout=10,
        sslmode="require"
    ) as conn:

        # Prevent duplicate test records.
        existing = conn.execute(
            """
            SELECT COUNT(*)
            FROM public.prediction_logs
            WHERE model_version = %s
            """,
            (TEST_MODEL_VERSION,)
        ).fetchone()[0]

        if existing > 0:

            raise RuntimeError(
                f"Found {existing} existing "
                f"{TEST_MODEL_VERSION} records. "
                "No records were inserted."
            )

        values = [

            (
                Jsonb(row["input_features"]),
                row["prediction"],
                row["probability_default"],
                row["risk"],
                row["model_version"]
            )

            for row in rows

        ]

        # psycopg 3: executemany belongs to Cursor.
        with conn.cursor() as cursor:

            cursor.executemany(
                insert_query,
                values
            )

        print(
            f"Successfully inserted "
            f"{len(values)} synthetic records."
        )


# ==========================================
# VERIFY INSERTION
# ==========================================

def verify_inserted_records():

    database_url = os.environ["DATABASE_URL"]

    with psycopg.connect(
        database_url,
        connect_timeout=10,
        sslmode="require"
    ) as conn:

        result = conn.execute(
            """
            SELECT
                COUNT(*) AS total_records,
                COUNT(*) FILTER (
                    WHERE risk = 'High Risk'
                ) AS high_risk,
                COUNT(*) FILTER (
                    WHERE risk = 'Medium Risk'
                ) AS medium_risk,
                COUNT(*) FILTER (
                    WHERE risk = 'Low Risk'
                ) AS low_risk
            FROM public.prediction_logs
            WHERE model_version = %s
            """,
            (TEST_MODEL_VERSION,)
        ).fetchone()

    total, high, medium, low = result

    print("\n========== INSERT VERIFICATION ==========")

    print(f"Total synthetic records: {total}")
    print(f"High Risk: {high}")
    print(f"Medium Risk: {medium}")
    print(f"Low Risk: {low}")

    print("==========================================")

    if total != N_RECORDS:

        raise RuntimeError(
            f"Expected {N_RECORDS} records, "
            f"but found {total}."
        )


# ==========================================
# MAIN
# ==========================================

def main():

    print("\n========== AIRFLOW TEST DATA GENERATOR ==========\n")

    if not os.environ.get("DATABASE_URL"):
        raise EnvironmentError(
            "DATABASE_URL is missing."
        )

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        raise EnvironmentError(
            "MLFLOW_TRACKING_URI is missing."
        )

    # Step 1: Load and verify champion.
    model, champion_version = load_champion_model()

    # Step 2: Generate 43 synthetic predictions.
    rows = generate_predictions(model)

    print(
        f"\nGenerated {len(rows)} synthetic predictions."
    )

    # Step 3: Insert records.
    save_synthetic_records(rows)

    # Step 4: Verify database records.
    verify_inserted_records()

    print("\n========== GENERATION COMPLETED ==========")

    print(
        f"Production champion remains v{champion_version}."
    )

    print("Checkpoint was not modified.")

    print("==========================================\n")


if __name__ == "__main__":

    main()
