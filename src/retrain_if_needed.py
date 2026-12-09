
from pathlib import Path
import json
import subprocess
import sys


STATUS_PATH = Path("reports/monitoring_status.json")
RETRAIN_SCRIPT = Path("src/retraining.py")


def main():

    print("\n========== CONDITIONAL RETRAINING ==========")

    # Check monitoring status file
    if not STATUS_PATH.exists():
        raise FileNotFoundError(
            "Monitoring status file not found."
        )

    with open(STATUS_PATH, "r") as file:
        monitoring = json.load(file)

    status = monitoring.get("status")

    print(f"Monitoring status: {status}")

    # Handle insufficient data
    if status == "INSUFFICIENT_DATA":
        print("Insufficient data. Retraining skipped.")
        return

    # Normal status
    if status == "NORMAL":
        print("No significant drift. Retraining skipped.")
        return

    # Warning status
    if status == "WARNING":
        print("Warning detected. Continue monitoring.")
        return

    # Critical status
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
