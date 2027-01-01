
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "model.pkl"
PREPROCESSOR_PATH = ROOT / "models" / "preprocessor.pkl"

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


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor


def get_sample_data():
    return pd.DataFrame([
        [30, "Male", 24, 15, 3, 5, "Basic", "Monthly", 500]
    ], columns=FEATURES)


def test_model_artifacts_exist():
    assert MODEL_PATH.exists()
    assert PREPROCESSOR_PATH.exists()


def test_model_loads_successfully():
    model, preprocessor = load_artifacts()
    assert model is not None
    assert preprocessor is not None


def test_model_has_expected_classes():
    model, _ = load_artifacts()
    assert set(model.classes_) == {0, 1}


def test_preprocessor_transforms_input():
    _, preprocessor = load_artifacts()
    transformed = preprocessor.transform(get_sample_data())

    assert transformed.shape[0] == 1
    assert transformed.shape[1] > 0


def test_model_prediction_is_valid():
    model, preprocessor = load_artifacts()
    transformed = preprocessor.transform(get_sample_data())

    prediction = model.predict(transformed)

    assert prediction[0] in [0, 1]


def test_prediction_probabilities_are_valid():
    model, preprocessor = load_artifacts()
    transformed = preprocessor.transform(get_sample_data())

    probabilities = model.predict_proba(transformed)

    assert probabilities.shape == (1, 2)
    assert np.isclose(probabilities.sum(), 1.0)
    assert np.all(probabilities >= 0)
    assert np.all(probabilities <= 1)


def test_model_supports_batch_predictions():
    model, preprocessor = load_artifacts()

    sample = pd.concat(
        [get_sample_data()] * 3,
        ignore_index=True,
    )

    transformed = preprocessor.transform(sample)
    predictions = model.predict(transformed)

    assert len(predictions) == 3
