
from pathlib import Path
from datetime import datetime, timezone
import json
import os

import joblib
import pandas as pd
import psycopg

from sklearn.model_selection import train_test_split

from evidently import Report
from evidently.presets import DataDriftPreset

try:
    from .preprocess import prepare_data, feature_engineering
except ImportError:
    from preprocess import prepare_data, feature_engineering


# ==================================
# Configuration
# ==================================

DATA_PATH = Path("data/UCI_Credit_Card.csv")
MODEL_PATH = Path("model.pkl")

REPORT_PATH = Path("reports/data_drift_report.html")
STATUS_PATH = Path("reports/monitoring_status.json")

WARNING_THRESHOLD = 0.20
CRITICAL_THRESHOLD = 0.30

BATCH_SIZE = 50
MINIMUM_RECORDS = 30


# ==================================
# Database connection
# ==================================

def get_database_connection():

    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        raise EnvironmentError(
            "DATABASE_URL is not configured."
        )

    return psycopg.connect(
        database_url,
        connect_timeout=10,
        sslmode="require"
    )


# ==================================
# Load checkpoint
# ==================================

def load_checkpoint():

    query = """
        SELECT
            last_successful_monitoring_at,
            last_successful_prediction_id
        FROM public.monitoring_state
        WHERE id = 1
    """

    with get_database_connection() as conn:
        checkpoint = conn.execute(query).fetchone()

    if not checkpoint:
        raise ValueError(
            "Monitoring checkpoint not found."
        )

    return checkpoint[0], checkpoint[1]


# ==================================
# Load reference data and model
# ==================================

def load_reference_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    X, y = prepare_data(df)

    _, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = joblib.load(MODEL_PATH)

    return X_test, model


# ==================================
# Load next production batch
# ==================================

def load_production_data():

    last_timestamp, last_prediction_id = (
        load_checkpoint()
    )

    if last_prediction_id is None:

        query = """
            SELECT
                id,
                created_at,
                input_features
            FROM public.prediction_logs
            WHERE created_at > %s
            ORDER BY created_at ASC, id ASC
            LIMIT %s
        """

        params = (
            last_timestamp,
            BATCH_SIZE
        )

    else:

        query = """
            SELECT
                id,
                created_at,
                input_features
            FROM public.prediction_logs
            WHERE (created_at, id) > (%s, %s)
            ORDER BY created_at ASC, id ASC
            LIMIT %s
        """

        params = (
            last_timestamp,
            last_prediction_id,
            BATCH_SIZE
        )

    with get_database_connection() as conn:
        rows = conn.execute(
            query,
            params
        ).fetchall()

    if not rows:
        return pd.DataFrame(), None

    batch = pd.DataFrame(
        [
            {
                "id": row[0],
                "created_at": row[1],
                "input_features": row[2]
            }
            for row in rows
        ]
    )

    # Save the final record position.
    batch_checkpoint = {
        "last_successful_prediction_id": str(
            batch.iloc[-1]["id"]
        ),
        "last_successful_monitoring_at": (
            batch.iloc[-1]["created_at"].isoformat()
        )
    }

    current_data = pd.DataFrame(
        batch["input_features"].tolist()
    )

    # Apply the same category cleaning used in training.
    current_data["EDUCATION"] = (
        current_data["EDUCATION"].replace({
            0: 4,
            5: 4,
            6: 4
        })
    )

    current_data["MARRIAGE"] = (
        current_data["MARRIAGE"].replace({
            0: 3
        })
    )

    # Apply the same feature engineering used in training.
    current_data = feature_engineering(
        current_data
    )

    return current_data, batch_checkpoint


# ==================================
# Add model predictions
# ==================================

def add_predictions(data, model):

    result = data.copy()

    result["prediction"] = model.predict(data)

    result["prediction_probability"] = (
        model.predict_proba(data)[:, 1]
    )

    return result


# ==================================
# Extract drift results
# ==================================

def extract_drift_results(snapshot):

    drifted_features = []
    monitored_features = []

    for result in snapshot.metric_results.values():

        metric_params = (
            result.metric_value_location.metric.params
        )

        if metric_params.get("type") != (
            "evidently:metric_v2:ValueDrift"
        ):
            continue

        column = metric_params.get("column")

        if not column:
            continue

        monitored_features.append(column)

        drift_detected = False

        for widget in result.widget:

            if not widget.params:
                continue

            counters = widget.params.get(
                "counters", []
            )

            for counter in counters:

                label = counter.get("label", "")

                if "Data drift detected" in label:
                    drift_detected = True
                    break

            if drift_detected:
                break

        if drift_detected:
            drifted_features.append(column)

    total_columns = len(monitored_features)
    drifted_count = len(drifted_features)

    if total_columns == 0:
        raise ValueError(
            "No feature drift metrics found in Evidently results."
        )

    return {
        "total_columns": total_columns,
        "drifted_count": drifted_count,
        "drift_percentage": (
            drifted_count / total_columns
        ),
        "drifted_features": drifted_features
    }


# ==================================
# Determine monitoring status
# ==================================

def determine_status(drift_percentage):

    if drift_percentage >= CRITICAL_THRESHOLD:
        return "CRITICAL"

    if drift_percentage >= WARNING_THRESHOLD:
        return "WARNING"

    return "NORMAL"


# ==================================
# Save monitoring status
# ==================================

def save_status(status_data):

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(STATUS_PATH, "w") as file:
        json.dump(
            status_data,
            file,
            indent=4
        )


# ==================================
# Save insufficient data status
# ==================================

def save_insufficient_data_status(record_count):

    save_status({
        "status": "INSUFFICIENT_DATA",
        "monitoring_type": "event_driven_batch",
        "data_source": "supabase_prediction_logs",
        "reference_source": "UCI_Credit_Card.csv",
        "total_production_records": record_count,
        "batch_size": BATCH_SIZE,
        "minimum_required_records": MINIMUM_RECORDS,
        "checkpoint_updated": False,
        "message": (
            "Not enough new prediction records "
            "to perform drift monitoring."
        ),
        "checked_at": datetime.now(
            timezone.utc
        ).isoformat()
    })

    REPORT_PATH.write_text(
        """
        <html>
        <body>
        <h1>Credit Default Monitoring</h1>
        <h2>INSUFFICIENT DATA</h2>
        <p>Not enough new prediction records.</p>
        </body>
        </html>
        """
    )

    print(
        f"Insufficient data: "
        f"{record_count}/{BATCH_SIZE}"
    )


# ==================================
# Run monitoring
# ==================================

def main():

    print("Loading reference data and model...")

    reference_data, model = load_reference_data()

    print("Loading next production batch...")

    current_data, batch_checkpoint = (
        load_production_data()
    )

    record_count = len(current_data)

    print(
        f"New production records: {record_count}"
    )

    if record_count < BATCH_SIZE:

        save_insufficient_data_status(
            record_count
        )

        return

    # Align production features with training.
    current_data = current_data.reindex(
        columns=reference_data.columns
    )

    if current_data.isnull().any().any():
        raise ValueError(
            "Production data contains missing feature values."
        )

    print("Generating model predictions...")

    reference = add_predictions(
        reference_data,
        model
    )

    current = add_predictions(
        current_data,
        model
    )

    print("Running Evidently monitoring...")

    report = Report(
        metrics=[
            DataDriftPreset()
        ]
    )

    snapshot = report.run(
        reference_data=reference,
        current_data=current
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    snapshot.save_html(
        str(REPORT_PATH)
    )

    drift_results = extract_drift_results(
        snapshot
    )

    drift_percentage = (
        drift_results["drift_percentage"]
    )

    status = determine_status(
        drift_percentage
    )

    monitoring_status = {
        "status": status,
        "monitoring_type": "event_driven_batch",
        "data_source": "supabase_prediction_logs",
        "reference_source": "UCI_Credit_Card.csv",
        "total_production_records": record_count,
        "batch_size": BATCH_SIZE,
        "total_columns": drift_results["total_columns"],
        "drifted_columns": drift_results["drifted_count"],
        "drift_percentage": round(
            drift_percentage, 4
        ),
        "drifted_features": (
            drift_results["drifted_features"]
        ),
        "thresholds": {
            "warning": WARNING_THRESHOLD,
            "critical": CRITICAL_THRESHOLD
        },
        "batch_checkpoint": batch_checkpoint,
        "checkpoint_updated": False,
        "checked_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "report_path": str(REPORT_PATH)
    }

    save_status(monitoring_status)

    print("\n========== MONITORING SUMMARY ==========")
    print(f"Production records: {record_count}")
    print(f"Total columns: {drift_results['total_columns']}")
    print(f"Drifted columns: {drift_results['drifted_count']}")
    print(f"Drift percentage: {drift_percentage:.2%}")
    print(f"Monitoring status: {status}")
    print(f"Drifted features: {drift_results['drifted_features']}")
    print("========================================")


if __name__ == "__main__":
    main()
