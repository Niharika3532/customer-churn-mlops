

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp, chi2_contingency


# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

INFERENCE_LOG_PATH = ROOT / "data" / "monitoring" / "inference_logs.csv"

REFERENCE_DATA_PATH = ROOT / "data" / "processed" / "X_train.csv"

SAMPLE_DATA_PATH = ROOT / "data" / "monitoring" / "scheduled_sample.csv"

DRIFT_REPORT_PATH = ROOT / "reports" / "drift_report.json"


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


# --------------------------------------------------
# GENERATE SAMPLE MONITORING DATA
# --------------------------------------------------

def generate_sample_data(
    reference_path=REFERENCE_DATA_PATH,
    output_path=SAMPLE_DATA_PATH,
    sample_size=500,
    simulate_drift=False,
    random_state=42,
):

    if sample_size <= 0:
        raise ValueError("Sample size must be greater than zero.")

    reference_df = pd.read_csv(reference_path)

    required_features = (
        NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    )

    missing = [
        feature
        for feature in required_features
        if feature not in reference_df.columns
    ]

    if missing:
        raise ValueError(
            f"Reference data is missing features: {missing}"
        )

    current_df = reference_df.sample(
        n=sample_size,
        replace=sample_size > len(reference_df),
        random_state=random_state,
    ).reset_index(drop=True)

    # Artificially change feature distributions for testing.
    if simulate_drift:

        for feature in NUMERICAL_FEATURES:
            current_df[feature] = reference_df[
                feature
            ].quantile(0.95)

        for feature in CATEGORICAL_FEATURES:
            current_df[feature] = (
                reference_df[feature].mode().iloc[0]
            )

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    current_df.to_csv(
        output_path,
        index=False,
    )

    print(f"Sample data created: {output_path}")
    print(f"Sample records: {len(current_df)}")

    if simulate_drift:
        print("Artificial drift simulation: enabled")
    else:
        print("Artificial drift simulation: disabled")

    return current_df


# --------------------------------------------------
# GENERATE DRIFT REPORT
# --------------------------------------------------

def generate_drift_report(
    reference_path=REFERENCE_DATA_PATH,
    current_path=INFERENCE_LOG_PATH,
    report_path=DRIFT_REPORT_PATH,
):

    reference_path = Path(reference_path)
    current_path = Path(current_path)
    report_path = Path(report_path)

    if not reference_path.exists():
        raise FileNotFoundError(
            f"Reference data not found: {reference_path}"
        )

    if not current_path.exists():
        raise FileNotFoundError(
            f"Current monitoring data not found: {current_path}"
        )

    reference_df = pd.read_csv(reference_path)
    current_df = pd.read_csv(current_path)

    if current_df.empty:
        raise ValueError("Current monitoring data is empty.")

    required_features = (
        NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    )

    missing = [
        feature
        for feature in required_features
        if feature not in current_df.columns
    ]

    if missing:
        raise ValueError(
            f"Current data is missing features: {missing}"
        )

    result = analyze_drift(
        reference_df,
        current_df,
    )

    report = {
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "reference_data": str(reference_path),
        "current_data": str(current_path),
        "reference_records": len(reference_df),
        "current_records": len(current_df),
        **result,
    }

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(report_path, "w") as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print("\nDrift monitoring completed.")
    print(
        f"Dataset drift detected: "
        f"{result['dataset_drift_detected']}"
    )
    print(
        f"Drifted features: "
        f"{result['drifted_features']}/"
        f"{result['total_features']}"
    )
    print(
        f"Drift share: "
        f"{result['drift_share_pct']}%"
    )
    print(f"Drift report saved: {report_path}")

    return report


# --------------------------------------------------
# COMMAND-LINE INTERFACE
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Customer Churn Data Drift Monitoring"
    )

    parser.add_argument(
        "--generate-sample-data",
        action="store_true",
        help="Generate sample monitoring data.",
    )

    parser.add_argument(
        "--simulate-drift",
        action="store_true",
        help="Introduce artificial drift into sample data.",
    )

    parser.add_argument(
        "--sample-size",
        type=int,
        default=500,
        help="Number of sample records to generate.",
    )

    parser.add_argument(
        "--current-data",
        type=Path,
        default=None,
        help="Path to current monitoring data.",
    )

    parser.add_argument(
        "--report",
        type=Path,
        default=DRIFT_REPORT_PATH,
        help="Path to save the drift report.",
    )

    args = parser.parse_args()

    if args.simulate_drift and not args.generate_sample_data:
        parser.error(
            "--simulate-drift requires --generate-sample-data"
        )

    if args.generate_sample_data:

        current_df = generate_sample_data(
            sample_size=args.sample_size,
            simulate_drift=args.simulate_drift,
        )

        current_path = SAMPLE_DATA_PATH

    else:

        current_path = (
            args.current_data
            if args.current_data is not None
            else INFERENCE_LOG_PATH
        )

    generate_drift_report(
        reference_path=REFERENCE_DATA_PATH,
        current_path=current_path,
        report_path=args.report,
    )


if __name__ == "__main__":
    main()
