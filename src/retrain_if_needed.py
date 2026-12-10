
from pathlib import Path
import json
import subprocess
import sys
from datetime import datetime, timezone


STATUS_PATH = Path("reports/monitoring_status.json")
RETRAIN_SCRIPT = Path("src/retraining.py")
RETRAINING_STATUS_PATH = Path("reports/retraining_status.json")


def save_retraining_status(status, message):
    RETRAINING_STATUS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result = {
        "status": status,
        "message": message,
        "checked_at": datetime.now(timezone.utc).isoformat()
    }

    with open(RETRAINING_STATUS_PATH, "w") as file:
        json.dump(result, file, indent=4)

    print(f"Retraining status: {status}")


def main():

    print("\n========== CONDITIONAL RETRAINING ==========")

    if not STATUS_PATH.exists():
        raise FileNotFoundError(
            "Monitoring status file not found."
        )

    with open(STATUS_PATH, "r") as file:
        monitoring = json.load(file)

    status = monitoring.get("status")

    print(f"Monitoring status: {status}")

    skipped_statuses = {
        "INSUFFICIENT_DATA": (
            "SKIPPED_INSUFFICIENT_DATA",
            "Insufficient data. Retraining skipped."
        ),
        "NORMAL": (
            "SKIPPED_NORMAL",
            "No significant drift. Retraining skipped."
        ),
        "WARNING": (
            "SKIPPED_WARNING",
            "Warning detected. Continue monitoring."
        )
    }

    if status in skipped_statuses:
        result_status, message = skipped_statuses[status]
        save_retraining_status(result_status, message)
        return

    if status == "CRITICAL":

        print("Critical drift detected.")
        print("Starting model retraining...")

        if not RETRAIN_SCRIPT.exists():
            raise FileNotFoundError(
                "Retraining script not found."
            )

        subprocess.run(
            [
                sys.executable,
                str(RETRAIN_SCRIPT)
            ],
            check=True
        )

        print("Retraining process completed.")
        return

    raise ValueError(
        f"Unknown monitoring status: {status}"
    )


if __name__ == "__main__":
    main()
