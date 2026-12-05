from src.retrain_if_needed import should_retrain


def test_should_retrain_only_on_drift():
    assert should_retrain(None) is False
    assert should_retrain({}) is False
    assert should_retrain({"status": "NORMAL"}) is False
    assert should_retrain({"status": "WARNING"}) is True
    assert should_retrain({"status": "CRITICAL"}) is True
