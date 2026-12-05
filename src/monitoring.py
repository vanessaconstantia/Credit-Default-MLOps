
from pathlib import Path
import json

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split

from evidently import Report
from evidently.presets import DataDriftPreset

try:
    from .preprocess import prepare_data
except ImportError:  # Running as a script: python src/monitoring.py
    from preprocess import prepare_data


# =========================
# Configuration
# =========================

DATA_PATH = Path("data/UCI_Credit_Card.csv")
MODEL_PATH = Path("model.pkl")

REPORT_PATH = Path("reports/data_drift_report.html")
STATUS_PATH = Path("reports/monitoring_status.json")

WARNING_THRESHOLD = 0.20
CRITICAL_THRESHOLD = 0.30


# =========================
# Load data and model
# =========================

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

    # Use the exact same split as train.py
    _, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = joblib.load(MODEL_PATH)

    return X_test, model


# =========================
# Generate simulated data
# =========================

def generate_current_data(reference_data):

    current_data = reference_data.sample(
        frac=1,
        random_state=42
    ).copy()

    # Simulate changes in customer financial behavior
    current_data["LIMIT_BAL"] *= 0.75

    current_data["PAY_AVG"] += 0.5

    current_data["PAY_DELAY_COUNT"] = (
        current_data["PAY_DELAY_COUNT"] + 1
    ).clip(0, 6)

    current_data["AVG_UTILIZATION"] += 0.10

    return current_data


# =========================
# Add model predictions
# =========================

def add_predictions(data, model):

    result = data.copy()

    result["prediction"] = model.predict(data)

    result["prediction_probability"] = (
        model.predict_proba(data)[:, 1]
    )

    return result


# =========================
# Extract drift results
# =========================

def extract_drift_results(snapshot):

    drifted_features = []
    monitored_features = []

    for result in snapshot.metric_results.values():

        metric_params = (
            result.metric_value_location.metric.params
        )

        # Only process individual feature drift metrics
        if metric_params.get("type") != (
            "evidently:metric_v2:ValueDrift"
        ):
            continue

        column = metric_params.get("column")

        if not column:
            continue

        monitored_features.append(column)

        drift_detected = False

        # Read drift status from Evidently widget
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

    drift_percentage = (
        drifted_count / total_columns
    )

    return {
        "total_columns": total_columns,
        "drifted_count": drifted_count,
        "drift_percentage": drift_percentage,
        "drifted_features": drifted_features
    }


# =========================
# Determine monitoring status
# =========================

def determine_status(drift_percentage):

    if drift_percentage >= CRITICAL_THRESHOLD:
        return "CRITICAL"

    elif drift_percentage >= WARNING_THRESHOLD:
        return "WARNING"

    return "NORMAL"


# =========================
# Run monitoring
# =========================

def main():

    print("Loading reference data and model...")

    X_test, model = load_reference_data()

    print("Generating simulated current data...")

    current_data = generate_current_data(X_test)

    print("Generating model predictions...")

    reference = add_predictions(X_test, model)

    current = add_predictions(current_data, model)

    # =========================
    # Evidently Data Drift Report
    # =========================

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

    # =========================
    # Save HTML Report
    # =========================

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    snapshot.save_html(str(REPORT_PATH))

    # =========================
    # Calculate Drift Status
    # =========================

    drift_results = extract_drift_results(snapshot)

    drift_percentage = drift_results["drift_percentage"]

    status = determine_status(drift_percentage)

    # =========================
    # Display Monitoring Results
    # =========================

    print("\n===================================")
    print("       MONITORING SUMMARY")
    print("===================================")

    print(
        f"Total Columns: "
        f"{drift_results['total_columns']}"
    )

    print(
        f"Drifted Columns: "
        f"{drift_results['drifted_count']}"
    )

    print(
        f"Drift Percentage: "
        f"{drift_percentage:.2%}"
    )

    print("\nDrifted Features:")

    if drift_results["drifted_features"]:

        for feature in drift_results["drifted_features"]:
            print(f"- {feature}")

    else:
        print("No drift detected.")

    print(f"\nMonitoring Status: {status}")

    # =========================
    # Save Status as JSON
    # =========================

    monitoring_status = {
        "status": status,
        "total_columns": drift_results["total_columns"],
        "drifted_columns": drift_results["drifted_count"],
        "drift_percentage": round(
            drift_percentage, 4
        ),
        "drifted_features": drift_results["drifted_features"],
        "thresholds": {
            "warning": WARNING_THRESHOLD,
            "critical": CRITICAL_THRESHOLD
        },
        "report_path": str(REPORT_PATH)
    }

    with open(STATUS_PATH, "w") as file:

        json.dump(
            monitoring_status,
            file,
            indent=4
        )

    # =========================
    # Final Output
    # =========================

    print("\n===================================")
    print("Monitoring completed!")
    print(f"HTML Report: {REPORT_PATH}")
    print(f"Status JSON: {STATUS_PATH}")
    print("===================================")


if __name__ == "__main__":
    main()
