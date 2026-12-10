
from pathlib import Path
import csv
import json
import subprocess

import pendulum

from airflow.sdk import dag, task
from airflow.providers.standard.operators.empty import EmptyOperator


@dag(
    dag_id="credit_default_ml_pipeline",
    description="Credit Default MLOps orchestration pipeline",
    start_date=pendulum.datetime(
        2026, 1, 1,
        tz="Asia/Jakarta"
    ),
    schedule="*/15 * * * *",
    catchup=False,
    max_active_runs=1,
    tags=["mlops", "credit-default"],
)
def credit_default_pipeline():

    # =====================================================
    # PROJECT CONFIGURATION
    # =====================================================

    project_root = Path(__file__).resolve().parents[1]

    ml_python = (
        project_root / "ml-venv" / "bin" / "python"
    )

    monitoring_status_path = (
        project_root / "reports" / "monitoring_status.json"
    )

    retraining_status_path = (
        project_root / "reports" / "retraining_status.json"
    )

    # =====================================================
    # SHARED COMMAND EXECUTOR
    # =====================================================

    def run_ml_command(arguments):

        env_file = project_root / ".env"

        if not ml_python.exists():
            raise FileNotFoundError(
                f"ML Python not found: {ml_python}"
            )

        if not env_file.exists():
            raise FileNotFoundError(
                ".env file not found"
            )

        command = [
            "bash",
            "-c",
            """
            set -e
            set -a
            source .env
            set +a

            export MLFLOW_TRACKING_USERNAME="$DAGSHUB_USERNAME"
            export MLFLOW_TRACKING_PASSWORD="$DAGSHUB_TOKEN"

            exec "$@"
            """,
            "airflow-ml",
            *arguments,
        ]

        subprocess.run(
            command,
            cwd=project_root,
            check=True,
        )

    # =====================================================
    # STEP 0: CHECK BATCH THRESHOLD
    # =====================================================

    @task.branch
    def check_batch_threshold():

        checker_script = (
            project_root / "src" / "check_batch_threshold.py"
        )

        if not checker_script.exists():
            raise FileNotFoundError(
                "check_batch_threshold.py not found"
            )

        command = [
            "bash",
            "-c",
            """
            set -e
            set -a
            source .env
            set +a

            exec "$@"
            """,
            "airflow-ml",
            str(ml_python),
            str(checker_script),
        ]

        result = subprocess.run(
            command,
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
        )

        output_lines = result.stdout.strip().splitlines()

        if not output_lines:
            raise ValueError(
                "Threshold checker returned empty output"
            )

        threshold_result = json.loads(
            output_lines[0]
        )

        record_count = threshold_result["record_count"]
        minimum_records = threshold_result["minimum_records"]
        ready = threshold_result["ready"]

        print(f"New records: {record_count}")
        print(f"Minimum records: {minimum_records}")

        if ready:

            print(
                "Threshold reached. Starting monitoring."
            )

            return "validate_data"

        print(
            "Insufficient data. Skipping monitoring."
        )

        return "skip_monitoring"

    # =====================================================
    # STEP 1: VALIDATE DATA
    # =====================================================

    @task
    def validate_data():

        data_path = (
            project_root / "data" / "UCI_Credit_Card.csv"
        )

        if not data_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {data_path}"
            )

        with open(
            data_path,
            "r",
            encoding="utf-8-sig"
        ) as file:

            reader = csv.DictReader(file)

            if reader.fieldnames is None:
                raise ValueError(
                    "Dataset is empty or has no header"
                )

            target_column = "default.payment.next.month"

            if target_column not in reader.fieldnames:
                raise ValueError(
                    f"Missing target column: {target_column}"
                )

            row_count = 0

            for row in reader:

                row_count += 1

                target = row[target_column]

                if target not in {"0", "1"}:
                    raise ValueError(
                        f"Invalid target value: {target}"
                    )

        if row_count == 0:
            raise ValueError(
                "Dataset contains no records"
            )

        print(
            f"Data validation successful. "
            f"Total records: {row_count}"
        )

        return row_count

    # =====================================================
    # STEP 2: MONITOR DATA DRIFT
    # =====================================================

    @task
    def monitor_drift():

        model_file = project_root / "model.pkl"

        monitoring_script = (
            project_root / "src" / "monitoring.py"
        )

        if not model_file.exists():
            raise FileNotFoundError(
                "model.pkl not found"
            )

        if not monitoring_script.exists():
            raise FileNotFoundError(
                "monitoring.py not found"
            )

        run_ml_command([
            str(ml_python),
            str(monitoring_script),
        ])

        if not monitoring_status_path.exists():
            raise FileNotFoundError(
                "Monitoring status file was not generated"
            )

        with open(monitoring_status_path) as file:
            monitoring = json.load(file)

        print(
            f"Monitoring status: {monitoring.get('status')}"
        )

    # =====================================================
    # STEP 3: CONDITIONAL RETRAINING
    # =====================================================

    @task
    def conditional_retraining():

        retraining_script = (
            project_root / "src" / "retrain_if_needed.py"
        )

        if not retraining_script.exists():
            raise FileNotFoundError(
                "retrain_if_needed.py not found"
            )

        run_ml_command([
            str(ml_python),
            str(retraining_script),
        ])

        if not retraining_status_path.exists():
            raise FileNotFoundError(
                "Retraining status file was not generated"
            )

        print(
            "Conditional retraining check completed."
        )

    # =====================================================
    # STEP 4: EVALUATE CANDIDATE
    # =====================================================

    @task
    def evaluate_candidate():

        if not retraining_status_path.exists():
            raise FileNotFoundError(
                "Retraining status file not found"
            )

        with open(retraining_status_path) as file:
            result = json.load(file)

        status = result.get("status")
        details = result.get("details", {})

        print("\n========== CANDIDATE EVALUATION ==========")

        print(f"Retraining status: {status}")

        if status == "REGISTERED":

            print(
                f"Selected model: "
                f"{details.get('selected_model')}"
            )

            print(
                f"Champion version: "
                f"{details.get('champion_version')}"
            )

            print(
                f"Candidate version: "
                f"{details.get('candidate_version')}"
            )

            print(
                f"Candidate ROC-AUC: "
                f"{details.get('candidate_roc_auc')}"
            )

            print(
                f"Candidate F1-score: "
                f"{details.get('candidate_f1_score')}"
            )

            print("Quality gate: PASSED")

        elif status == "QUALITY_GATE_FAILED":

            print("Quality gate: FAILED")

            print(
                f"Candidate ROC-AUC: "
                f"{details.get('candidate_roc_auc')}"
            )

            print(
                f"Required ROC-AUC: "
                f"{details.get('minimum_required_roc_auc')}"
            )

            print("Candidate will not be registered.")

        elif status in {
            "SKIPPED_INSUFFICIENT_DATA",
            "SKIPPED_NORMAL",
            "SKIPPED_WARNING",
        }:

            print(
                "Retraining was skipped. "
                "No candidate evaluation was performed."
            )

        else:

            raise ValueError(
                f"Unexpected retraining status: {status}"
            )

        print("==========================================")

        return status

    # =====================================================
    # STEP 5: VERIFY MLFLOW REGISTRATION
    # =====================================================

    @task
    def register_candidate():

        if not retraining_status_path.exists():
            raise FileNotFoundError(
                "Retraining status file not found"
            )

        with open(retraining_status_path) as file:
            result = json.load(file)

        status = result.get("status")
        details = result.get("details", {})

        print("\n========== MLFLOW VERIFICATION ==========")

        if status != "REGISTERED":

            print(
                f"Registration verification skipped. "
                f"Retraining status: {status}"
            )

            return

        candidate_version = details.get(
            "candidate_version"
        )

        if not candidate_version:
            raise ValueError(
                "Candidate version is missing from status file"
            )

        verification_code = f"""
from mlflow import MlflowClient
import os

tracking_uri = os.environ["MLFLOW_TRACKING_URI"]

client = MlflowClient(
    tracking_uri=tracking_uri
)

model_name = "CreditDefaultBestModel"
candidate_version = {str(candidate_version)!r}

model = client.get_model_version(
    name=model_name,
    version=candidate_version
)

print("MLflow registration verified.")
print(f"Model name: {{model.name}}")
print(f"Candidate version: {{model.version}}")
print(f"Model status: {{model.status}}")

if str(model.version) != candidate_version:
    raise ValueError("Candidate version mismatch.")
"""

        run_ml_command([
            str(ml_python),
            "-c",
            verification_code,
        ])

        print(
            "Candidate registration verified successfully."
        )

        print(
            "Production champion alias was not changed."
        )

        print("========================================")

    # =====================================================
    # STEP 6: UPDATE SUPABASE CHECKPOINT
    # =====================================================

    @task
    def update_monitoring_checkpoint():

        if not monitoring_status_path.exists():
            raise FileNotFoundError(
                "Monitoring status file not found"
            )

        with open(monitoring_status_path) as file:
            monitoring = json.load(file)

        status = monitoring.get("status")

        print("\n========== CHECKPOINT UPDATE ==========")

        print(f"Monitoring status: {status}")

        # Do not update checkpoint if data is insufficient.
        if status == "INSUFFICIENT_DATA":

            print(
                "Insufficient data. Checkpoint not updated."
            )

            return "SKIPPED_INSUFFICIENT_DATA"

        record_count = monitoring.get(
            "total_production_records", 0
        )

        minimum_records = monitoring.get(
            "minimum_required_records", 50
        )

        if record_count < minimum_records:
            raise ValueError(
                f"Invalid batch size: "
                f"{record_count}/{minimum_records}"
            )

        checkpoint = monitoring.get(
            "batch_checkpoint"
        )

        if not checkpoint:
            raise ValueError(
                "Batch checkpoint missing from monitoring status"
            )

        checkpoint_timestamp = checkpoint.get(
            "last_successful_monitoring_at"
        )

        prediction_id = checkpoint.get(
            "last_successful_prediction_id"
        )

        if not checkpoint_timestamp or not prediction_id:
            raise ValueError(
                "Incomplete checkpoint information"
            )

        update_code = """
import os
import sys
import psycopg

timestamp = sys.argv[1]
prediction_id = sys.argv[2]
monitoring_status = sys.argv[3]

database_url = os.environ.get("DATABASE_URL")

if not database_url:
    raise EnvironmentError("DATABASE_URL is missing")

query = '''
    UPDATE public.monitoring_state
    SET
        last_successful_monitoring_at = %s,
        last_successful_prediction_id = %s,
        monitoring_status = %s,
        last_triggered_at = NULL
    WHERE id = 1
    RETURNING id
'''

with psycopg.connect(
    database_url,
    connect_timeout=10,
    sslmode="require"
) as conn:

    result = conn.execute(
        query,
        (timestamp, prediction_id, monitoring_status)
    ).fetchone()

    if not result:
        raise ValueError(
            "Monitoring checkpoint row not found"
        )

print("Checkpoint updated successfully.")
print("Checkpoint row:", result[0])
print("Monitoring status:", monitoring_status)
"""

        run_ml_command([
            str(ml_python),
            "-c",
            update_code,
            checkpoint_timestamp,
            prediction_id,
            status,
        ])

        print(
            "Supabase checkpoint update completed."
        )

        print("======================================")

        return "CHECKPOINT_UPDATED"

    # =====================================================
    # SKIP MONITORING
    # =====================================================

    skip_monitoring = EmptyOperator(
        task_id="skip_monitoring"
    )

    # =====================================================
    # TASK DEPENDENCIES
    # =====================================================

    threshold = check_batch_threshold()

    data = validate_data()

    drift = monitor_drift()

    retraining = conditional_retraining()

    evaluation = evaluate_candidate()

    registration = register_candidate()

    checkpoint = update_monitoring_checkpoint()

    # Branching:
    # If threshold >= 50, validate and run pipeline.
    # Otherwise, skip the monitoring pipeline.

    threshold >> [data, skip_monitoring]

    data >> drift
    drift >> retraining
    retraining >> evaluation
    evaluation >> registration
    registration >> checkpoint

credit_default_pipeline()
