
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

INPUT_PATH = Path("data/ingested/customer_churn.csv")

TRAIN_PATH = Path("data/processed/train.csv")
TEST_PATH = Path("data/processed/test.csv")

TARGET = "Churn"


def main():
    with open("params.yaml", "r", encoding="utf-8") as file:
        params = yaml.safe_load(file)

    data = pd.read_csv(INPUT_PATH)

    if TARGET not in data.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    if data.isnull().any().any():
        raise ValueError(
            "Missing values found. Handle them before splitting."
        )

    # Remove exact duplicate records.
    before = len(data)
    data = data.drop_duplicates().reset_index(drop=True)

    print(f"Removed {before - len(data)} duplicate rows.")

    X = data.drop(columns=[TARGET])
    y = data[TARGET]

    if y.nunique() != 2:
        raise ValueError("Churn must contain exactly two classes.")

    # Split before any scaling or encoding.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(params["test_size"]),
        random_state=int(params["random_state"]),
        stratify=y,
    )

    train = X_train.copy()
    train[TARGET] = y_train

    test = X_test.copy()
    test[TARGET] = y_test

    TRAIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEST_PATH.parent.mkdir(parents=True, exist_ok=True)

    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    print("\nPreprocessing completed successfully!")
    print(f"Training data: {train.shape}")
    print(f"Testing data: {test.shape}")
    print(f"\nTraining churn distribution:\n{y_train.value_counts()}")
    print(f"\nTesting churn distribution:\n{y_test.value_counts()}")
    print(f"\nSaved: {TRAIN_PATH}")
    print(f"Saved: {TEST_PATH}")


if __name__ == "__main__":
    main()
