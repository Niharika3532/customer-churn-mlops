
from pathlib import Path
import pandas as pd

TRAIN_INPUT = Path("data/processed/train.csv")
TEST_INPUT = Path("data/processed/test.csv")

X_TRAIN_PATH = Path("data/processed/X_train.csv")
X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")

FEATURE_COLUMNS = [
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

TARGET = "Churn"


def transform_split(input_path):
    data = pd.read_csv(input_path)

    required_columns = FEATURE_COLUMNS + [TARGET]

    missing = sorted(set(required_columns) - set(data.columns))

    if missing:
        raise ValueError(
            f"Missing columns in {input_path}: {missing}"
        )

    # Select features and separate the target.
    X = data[FEATURE_COLUMNS].copy()
    y = data[TARGET].copy()

    return X, y


def main():
    X_train, y_train = transform_split(TRAIN_INPUT)
    X_test, y_test = transform_split(TEST_INPUT)

    # Verify that both splits have the same feature structure.
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training and testing feature columns do not match.")

    if not set(y_train.unique()).issubset({0, 1}):
        raise ValueError("Training target must contain only 0 and 1.")

    if not set(y_test.unique()).issubset({0, 1}):
        raise ValueError("Testing target must contain only 0 and 1.")

    X_TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)

    X_train.to_csv(X_TRAIN_PATH, index=False)
    X_test.to_csv(X_TEST_PATH, index=False)

    y_train.to_frame(name=TARGET).to_csv(Y_TRAIN_PATH, index=False)
    y_test.to_frame(name=TARGET).to_csv(Y_TEST_PATH, index=False)

    print("Feature engineering completed successfully!")
    print(f"X_train: {X_train.shape}")
    print(f"X_test: {X_test.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_test: {y_test.shape}")
    print(f"\nFeatures: {list(X_train.columns)}")
    print("\nSaved all four files under data/processed/")


if __name__ == "__main__":
    main()
