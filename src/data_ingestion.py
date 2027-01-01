
from pathlib import Path
import pandas as pd

RAW_PATH = Path("data/raw/customer_churn.csv")
OUTPUT_PATH = Path("data/ingested/customer_churn.csv")

REQUIRED_COLUMNS = [
    "Age",
    "Gender",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Subscription Type",
    "Contract Length",
    "Total Spend",
    "Churn",
]


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_PATH}"
        )

    data = pd.read_csv(RAW_PATH)

    missing_columns = sorted(
        set(REQUIRED_COLUMNS) - set(data.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Explicitly exclude CustomerID and Last Interaction.
    data = data[REQUIRED_COLUMNS].copy()

    if data.empty:
        raise ValueError("The input dataset is empty.")

    if data["Churn"].isna().any():
        raise ValueError("Churn contains missing values.")

    if not set(data["Churn"].unique()).issubset({0, 1}):
        raise ValueError("Churn must contain only 0 and 1.")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT_PATH, index=False)

    print("Data ingestion completed successfully!")
    print(f"Rows: {data.shape[0]}")
    print(f"Columns: {data.shape[1]}")
    print(f"Features: {list(data.columns)}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
