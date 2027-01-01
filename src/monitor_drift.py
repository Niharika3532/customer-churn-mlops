
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

INFERENCE_LOG_PATH = ROOT / "data" / "monitoring" / "inference_logs.csv"
REFERENCE_DATA_PATH = ROOT / "data" / "processed" / "X_train.csv"


# --------------------------------------------------
# FEATURE CONFIGURATION
# --------------------------------------------------

NUMERICAL_FEATURES = [
    "Age",
    "Tenure",
    "Usage Frequency",
    "Support Calls",
    "Payment Delay",
    "Total Spend",
]

CATEGORICAL_FEATURES = [
    "Gender",
    "Subscription Type",
    "Contract Length",
]

DRIFT_THRESHOLD = 0.05
DATASET_DRIFT_SHARE_THRESHOLD = 0.50


# --------------------------------------------------
# LOG PRODUCTION INFERENCE
# --------------------------------------------------

def log_inference(input_data, prediction, churn_probability):

    INFERENCE_LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    record = input_data.iloc[0].to_dict()

    record["Prediction"] = int(prediction)
    record["Churn Probability"] = churn_probability
    record["Timestamp"] = datetime.now(
        timezone.utc
    ).isoformat()

    log_exists = INFERENCE_LOG_PATH.exists()

    pd.DataFrame([record]).to_csv(
        INFERENCE_LOG_PATH,
        mode="a",
        header=not log_exists,
        index=False,
    )


# --------------------------------------------------
# LOAD INFERENCE LOGS
# --------------------------------------------------

def load_inference_logs(path=INFERENCE_LOG_PATH):

    if not path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(path)

    except pd.errors.EmptyDataError:
        return pd.DataFrame()


# --------------------------------------------------
# DATA DRIFT ANALYSIS
# --------------------------------------------------

def analyze_drift(reference_df, current_df):

    feature_results = {}

    # Numerical feature drift using KS test
    for feature in NUMERICAL_FEATURES:

        reference_values = pd.to_numeric(
            reference_df[feature],
            errors="coerce",
        ).dropna()

        current_values = pd.to_numeric(
            current_df[feature],
            errors="coerce",
        ).dropna()

        if reference_values.empty or current_values.empty:
            continue

        statistic, p_value = ks_2samp(
            reference_values,
            current_values,
        )

        reference_mean = float(reference_values.mean())
        current_mean = float(current_values.mean())

        feature_results[feature] = {
            "test": "KS test",
            "p_value": float(p_value),
            "statistic": float(statistic),
            "reference_mean": reference_mean,
            "current_mean": current_mean,
            "mean_shift": current_mean - reference_mean,
            "drift_detected": bool(
                p_value < DRIFT_THRESHOLD
            ),
        }

    # Categorical feature drift using Chi-square test
    for feature in CATEGORICAL_FEATURES:

        reference_values = (
            reference_df[feature].dropna().astype(str)
        )

        current_values = (
            current_df[feature].dropna().astype(str)
        )

        if reference_values.empty or current_values.empty:
            continue

        categories = sorted(
            set(reference_values.unique())
            | set(current_values.unique())
        )

        reference_counts = (
            reference_values.value_counts()
            .reindex(categories, fill_value=0)
        )

        current_counts = (
            current_values.value_counts()
            .reindex(categories, fill_value=0)
        )

        contingency = [
            reference_counts.values,
            current_counts.values,
        ]

        if len(categories) < 2:
            continue

        statistic, p_value, _, _ = chi2_contingency(
            contingency
        )

        feature_results[feature] = {
            "test": "Chi-square test",
            "p_value": float(p_value),
            "statistic": float(statistic),
            "reference_mean": None,
            "current_mean": None,
            "mean_shift": None,
            "drift_detected": bool(
                p_value < DRIFT_THRESHOLD
            ),
        }

    # Overall dataset drift
    total_features = len(feature_results)

    drifted_features = sum(
        result["drift_detected"]
        for result in feature_results.values()
    )

    drift_share_pct = (
        drifted_features / total_features * 100
        if total_features else 0
    )

    return {
        "dataset_drift_detected": bool(
            total_features > 0
            and drift_share_pct
            >= DATASET_DRIFT_SHARE_THRESHOLD * 100
        ),
        "drifted_features": drifted_features,
        "total_features": total_features,
        "drift_share_pct": round(drift_share_pct, 2),
        "features": feature_results,
    }
