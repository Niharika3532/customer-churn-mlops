
import numpy as np
import pandas as pd

import src.monitor_drift as monitoring


FEATURES = [
    "Age",
    "Gender",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Subscription Type",
    "Contract Length",
    "Total Spend",
]


def create_reference_data():
    rng = np.random.default_rng(42)
    size = 200

    return pd.DataFrame({
        "Age": rng.normal(40, 10, size),
        "Gender": rng.choice(["Male", "Female"], size),
        "Tenure": rng.normal(30, 10, size),
        "Usage Frequency": rng.normal(15, 5, size),
        "Support Calls": rng.normal(5, 2, size),
        "Payment Delay": rng.normal(15, 5, size),
        "Subscription Type": rng.choice(
            ["Basic", "Standard", "Premium"], size
        ),
        "Contract Length": rng.choice(
            ["Monthly", "Quarterly", "Annual"], size
        ),
        "Total Spend": rng.normal(500, 100, size),
    })


def test_log_inference_creates_file(tmp_path, monkeypatch):
    log_path = tmp_path / "inference_logs.csv"

    monkeypatch.setattr(
        monitoring,
        "INFERENCE_LOG_PATH",
        log_path,
    )

    input_data = pd.DataFrame([{
        "Age": 30,
        "Gender": "Male",
        "Tenure": 24,
        "Usage Frequency": 15,
        "Support Calls": 3,
        "Payment Delay": 5,
        "Subscription Type": "Basic",
        "Contract Length": "Monthly",
        "Total Spend": 500,
    }])

    monitoring.log_inference(
        input_data,
        prediction=0,
        churn_probability=0.15,
    )

    assert log_path.exists()

    logs = pd.read_csv(log_path)

    assert len(logs) == 1
    assert logs.loc[0, "Prediction"] == 0
    assert np.isclose(
        logs.loc[0, "Churn Probability"],
        0.15,
    )


def test_load_inference_logs(tmp_path):
    log_path = tmp_path / "inference_logs.csv"

    pd.DataFrame({
        "Prediction": [0, 1],
        "Churn Probability": [0.15, 0.85],
    }).to_csv(log_path, index=False)

    logs = monitoring.load_inference_logs(log_path)

    assert len(logs) == 2


def test_load_missing_inference_logs(tmp_path):
    log_path = tmp_path / "missing_logs.csv"

    logs = monitoring.load_inference_logs(log_path)

    assert logs.empty


def test_analyze_drift_with_similar_data():
    reference = create_reference_data()

    result = monitoring.analyze_drift(
        reference,
        reference.copy(),
    )

    assert result["dataset_drift_detected"] is False
    assert result["drifted_features"] == 0


def test_analyze_drift_detects_distribution_shift():
    reference = create_reference_data()
    current = reference.copy()

    rng = np.random.default_rng(100)

    for feature in monitoring.NUMERICAL_FEATURES:
        current[feature] = rng.normal(500, 5, len(current))

    result = monitoring.analyze_drift(reference, current)

    assert result["drifted_features"] >= 1
    assert result["dataset_drift_detected"] is True


def test_drift_report_contains_expected_fields():
    reference = create_reference_data()

    result = monitoring.analyze_drift(
        reference,
        reference.copy(),
    )

    assert "dataset_drift_detected" in result
    assert "drifted_features" in result
    assert "total_features" in result
    assert "drift_share_pct" in result
    assert "features" in result

    for feature in FEATURES:
        assert feature in result["features"]
