"""Run retraining only when monitoring reports data drift.

Usage:
    python src/retrain_if_needed.py
    python src/retrain_if_needed.py --force

Run from the repository root, because the monitoring and retraining
scripts use paths relative to the project root.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


STATUS_PATH = Path("reports/monitoring_status.json")
RETRAINING_SCRIPT = Path(__file__).resolve().with_name("retraining.py")

DRIFT_STATUSES = {"WARNING", "CRITICAL"}


def load_monitoring_status(path=STATUS_PATH):
    """Return the monitoring status dictionary, or None if it is missing."""
    if not path.exists():
        return None

    with open(path) as file:
        return json.load(file)


def should_retrain(status):
    """Retrain only for WARNING or CRITICAL monitoring status."""
    if not status:
        return False

    return status.get("status") in DRIFT_STATUSES


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Retrain the model when Evidently reports data drift."
        )
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain even when monitoring status is NORMAL.",
    )
    parser.add_argument(
        "--status-path",
        type=Path,
        default=STATUS_PATH,
        help="Path to the monitoring status JSON file.",
    )
    args = parser.parse_args(argv)

    status = load_monitoring_status(args.status_path)

    if args.force:
        print("Forced retraining requested.")

    elif status is None:
        print(
            f"Monitoring status not found: {args.status_path}"
        )
        print("Run `python src/monitoring.py` first.")
        return 1

    elif not should_retrain(status):
        drift = float(status.get("drift_percentage") or 0)

        print(
            f"Monitoring status is "
            f"{status.get('status', 'UNKNOWN')} "
            f"({drift:.2%} drift). Retraining skipped."
        )
        return 0

    else:
        drift = float(status.get("drift_percentage") or 0)

        print(
            f"Monitoring status is {status.get('status')} "
            f"({drift:.2%} drift). Starting retraining..."
        )

    result = subprocess.run(
        [sys.executable, str(RETRAINING_SCRIPT)]
    )

    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
