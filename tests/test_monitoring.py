
import json
import pandas as pd

from src.monitoring import (
    CRITICAL_THRESHOLD,
    WARNING_THRESHOLD,
    MINIMUM_RECORDS,
    determine_status,
    save_insufficient_data_status,
)


def test_determine_status_thresholds():
    assert determine_status(0.0) == "NORMAL"
    assert determine_status(WARNING_THRESHOLD - 0.001) == "NORMAL"
    assert determine_status(WARNING_THRESHOLD) == "WARNING"
    assert determine_status(CRITICAL_THRESHOLD - 0.001) == "WARNING"
    assert determine_status(CRITICAL_THRESHOLD) == "CRITICAL"
    assert determine_status(1.0) == "CRITICAL"


def test_save_insufficient_data_status(tmp_path, monkeypatch):

    import src.monitoring as monitoring

    monkeypatch.setattr(
        monitoring,
        "STATUS_PATH",
        tmp_path / "monitoring_status.json"
    )

    monkeypatch.setattr(
        monitoring,
        "REPORT_PATH",
        tmp_path / "data_drift_report.html"
    )

    record_count = 1

    save_insufficient_data_status(record_count)

    with open(tmp_path / "monitoring_status.json") as file:
        result = json.load(file)

    assert result["status"] == "INSUFFICIENT_DATA"
    assert result["monitoring_type"] == "event_driven_batch"
    assert result["total_production_records"] == record_count
    assert result["minimum_required_records"] == MINIMUM_RECORDS

    assert (tmp_path / "data_drift_report.html").exists()
