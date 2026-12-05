import pandas as pd
import pytest

from src.monitoring import (
    CRITICAL_THRESHOLD,
    WARNING_THRESHOLD,
    determine_status,
    generate_current_data,
)


def test_determine_status_thresholds():
    assert determine_status(0.0) == "NORMAL"
    assert determine_status(WARNING_THRESHOLD - 0.001) == "NORMAL"
    assert determine_status(WARNING_THRESHOLD) == "WARNING"
    assert determine_status(CRITICAL_THRESHOLD - 0.001) == "WARNING"
    assert determine_status(CRITICAL_THRESHOLD) == "CRITICAL"
    assert determine_status(1.0) == "CRITICAL"


def test_generate_current_data_simulates_behavior_change():
    reference = pd.DataFrame(
        {
            "LIMIT_BAL": [10000.0],
            "PAY_AVG": [0.0],
            "PAY_DELAY_COUNT": [0],
            "AVG_UTILIZATION": [0.1],
        }
    )

    current = generate_current_data(reference)

    assert len(current) == len(reference)

    assert current["LIMIT_BAL"].tolist() == pytest.approx(
        [7500.0]
    )
    assert current["PAY_AVG"].tolist() == pytest.approx(
        [0.5]
    )
    assert current["PAY_DELAY_COUNT"].tolist() == [1]
    assert current["AVG_UTILIZATION"].tolist() == pytest.approx(
        [0.2]
    )
