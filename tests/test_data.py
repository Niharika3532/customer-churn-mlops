
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "data" / "processed" / "X_train.csv"
TEST_PATH = ROOT / "data" / "processed" / "X_test.csv"

EXPECTED_COLUMNS = [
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


def test_training_data_exists():
    assert TRAIN_PATH.exists()


def test_testing_data_exists():
    assert TEST_PATH.exists()


def test_training_data_columns():
    df = pd.read_csv(TRAIN_PATH)
    assert list(df.columns) == EXPECTED_COLUMNS


def test_testing_data_columns():
    df = pd.read_csv(TEST_PATH)
    assert list(df.columns) == EXPECTED_COLUMNS


def test_training_data_has_no_missing_values():
    df = pd.read_csv(TRAIN_PATH)
    assert not df.isnull().any().any()


def test_testing_data_has_no_missing_values():
    df = pd.read_csv(TEST_PATH)
    assert not df.isnull().any().any()


def test_training_data_is_not_empty():
    df = pd.read_csv(TRAIN_PATH)
    assert len(df) > 0


def test_testing_data_is_not_empty():
    df = pd.read_csv(TEST_PATH)
    assert len(df) > 0
