
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.monitor_drift import (
    REFERENCE_DATA_PATH,
    INFERENCE_LOG_PATH,
    analyze_drift,
    load_inference_logs,
    log_inference,
)


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "model.pkl"
PREPROCESSOR_PATH = ROOT / "models" / "preprocessor.pkl"
METRICS_PATH = ROOT / "reports" / "metrics.json"
EVALUATION_PATH = ROOT / "reports" / "evaluation_details.json"
METADATA_PATH = ROOT / "models" / "metadata.json"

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

st.set_page_config(
    page_title="ChurnShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==========================================================
# 2. LOAD PROJECT ARTIFACTS
# ==========================================================

@st.cache_resource
def load_artifacts():
    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor


@st.cache_data
def load_json(path):
    if not path.exists():
        return {}

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_reference_data():
    if not REFERENCE_DATA_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(REFERENCE_DATA_PATH)


try:
    model, preprocessor = load_artifacts()

    metrics = load_json(METRICS_PATH)
    evaluation = load_json(EVALUATION_PATH)
    metadata = load_json(METADATA_PATH)
    reference_df = load_reference_data()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.stop()


# ==========================================================
# 3. METRIC HELPERS
# ==========================================================

def get_champion_metrics():

    champion_name = metrics.get(
        "champion_model",
        "DecisionTree",
    )

    model_metrics = metrics.get("models", {})

    if not isinstance(model_metrics, dict):
        return champion_name, {}

    champion_data = model_metrics.get(
        champion_name,
        {},
    )

    return champion_name, champion_data


def percentage(value, already_percentage=False):

    if value is None:
        return "N/A"

    value = float(value)

    if not already_percentage:
        value *= 100

    return f"{value:.2f}%"


champion_name, champion_metrics = get_champion_metrics()

test_accuracy = champion_metrics.get("test_accuracy")
f1_macro = champion_metrics.get("f1_macro")
precision_macro = champion_metrics.get("precision_macro")
recall_macro = champion_metrics.get("recall_macro")


# ==========================================================
# 4. SIDEBAR
# ==========================================================

st.sidebar.title("🛡️ ChurnShield AI")
st.sidebar.caption("Customer Intelligence Platform")

st.sidebar.divider()

st.sidebar.subheader("Active Champion")

st.sidebar.success(
    f"{champion_name} · Active"
)

st.sidebar.divider()

st.sidebar.subheader("Model Performance")

col1, col2 = st.sidebar.columns(2)

with col1:
    st.metric(
        "Test Accuracy",
        percentage(test_accuracy, already_percentage=True),
    )

with col2:
    st.metric(
        "F1 Score",
        percentage(f1_macro),
    )

st.sidebar.subheader("Log Inferences")

inference_logs = load_inference_logs()

st.sidebar.metric(
    "Total Records",
    len(inference_logs),
)

if st.sidebar.button("Clear Inference Logs", type="secondary"):

    if INFERENCE_LOG_PATH.exists():
        INFERENCE_LOG_PATH.unlink()

    st.sidebar.success("Inference logs cleared!")
    st.rerun()

# ==========================================================
# 5. MAIN HEADER
# ==========================================================

st.title("🛡️ ChurnShield AI")

st.caption(
    "Customer Intelligence Platform | "
    "Production Model Serving and Monitoring"
)

st.divider()


# ==========================================================
# 6. APPLICATION TABS
# ==========================================================

tab_inference, tab_performance, tab_drift = st.tabs(
    [
        "📊 Live Inference",
        "📈 Model Performance",
        "🛡️ Drift Monitoring",
    ]
)


# ==========================================================
# TAB 1: LIVE INFERENCE
# ==========================================================

with tab_inference:

    st.subheader("Live Customer Churn Prediction")

    st.write(
        "Enter customer information to predict churn."
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=30,
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"],
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=1,
            max_value=600,
            value=24,
        )

    with col2:

        usage_frequency = st.number_input(
            "Usage Frequency",
            min_value=0,
            max_value=10000,
            value=15,
        )

        support_calls = st.number_input(
            "Support Calls",
            min_value=0,
            max_value=1000,
            value=3,
        )

        payment_delay = st.number_input(
            "Payment Delay (days)",
            min_value=0,
            max_value=365,
            value=5,
        )

    with col3:

        subscription_type = st.selectbox(
            "Subscription Type",
            ["Basic", "Standard", "Premium"],
        )

        contract_length = st.selectbox(
            "Contract Length",
            ["Monthly", "Quarterly", "Annual"],
        )

        total_spend = st.number_input(
            "Total Spend",
            min_value=0,
            max_value=1000000,
            value=500,
            step=50,
        )

    st.divider()

    predict_button = st.button(
        "Predict Customer Churn",
        type="primary",
        width="stretch",
    )

    # ------------------------------------------------------
    # MAKE PREDICTION
    # ------------------------------------------------------

    if predict_button:

        input_data = pd.DataFrame(
            [[
                age,
                gender,
                tenure,
                usage_frequency,
                support_calls,
                payment_delay,
                subscription_type,
                contract_length,
                total_spend,
            ]],
            columns=FEATURES,
        )

        try:

            transformed_data = preprocessor.transform(
                input_data
            )

            probabilities = model.predict_proba(
                transformed_data
            )[0]

            classes = list(model.classes_)

            churn_probability = float(
                probabilities[classes.index(1)]
            )

            stay_probability = float(
                probabilities[classes.index(0)]
            )

            prediction = int(
                churn_probability >= 0.50
            )

            st.session_state["prediction_result"] = {
                "prediction": prediction,
                "churn_probability": churn_probability,
                "stay_probability": stay_probability,
            }

            log_inference(
                input_data,
                prediction,
                churn_probability,
            )
            
            # Old drift results are no longer current.
            st.session_state.pop(
                "drift_report",
                None,
            )
            st.rerun()
        except Exception as error:

            st.session_state.pop(
                "prediction_result",
                None,
            )

            st.error(
                f"Prediction failed: {error}"
            )

    # ------------------------------------------------------
    # DISPLAY RESULT
    # ------------------------------------------------------

    if "prediction_result" in st.session_state:

        result = st.session_state["prediction_result"]

        st.divider()

        if result["prediction"] == 1:

            st.error("🚨 LIKELY TO CHURN")

        else:

            st.success("✅ LIKELY TO STAY")

        probability_col1, probability_col2 = st.columns(2)

        with probability_col1:

            st.metric(
                "Churn Probability",
                f"{result['churn_probability'] * 100:.2f}%",
            )

            st.progress(
                result["churn_probability"]
            )

        with probability_col2:

            st.metric(
                "Stay Probability",
                f"{result['stay_probability'] * 100:.2f}%",
            )

            st.progress(
                result["stay_probability"]
            )


# ==========================================================
# TAB 2: MODEL PERFORMANCE
# ==========================================================

with tab_performance:

    st.subheader("Model Performance")

    st.caption(
        f"Evaluation results for the active champion: {champion_name}"
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Test Accuracy",
            percentage(
                test_accuracy,
                already_percentage=True,
            ),
        )

    with col2:

        st.metric(
            "Precision",
            percentage(precision_macro),
        )

    with col3:

        st.metric(
            "Recall",
            percentage(recall_macro),
        )

    with col4:

        st.metric(
            "F1 Score",
            percentage(f1_macro),
        )

    st.divider()

    st.markdown("#### Active Champion Details")

    detail_col1, detail_col2 = st.columns(2)

    with detail_col1:

        st.write(f"**Model:** {champion_name}")
        st.write("**Status:** Active Champion")

        st.write(
            f"**Model ID:** {metadata.get('model_id', 'N/A')}"
        )

    with detail_col2:

        st.write(
            "**Cross-validation Accuracy:**",
            percentage(
                metadata.get("cv_validation_accuracy"),
                already_percentage=True,
            ),
        )

        model_size = metadata.get(
            "model_size_mb",
            metadata.get("size_mb"),
        )

        if model_size is not None:

            st.write(
                f"**Model Size:** {float(model_size):.4f} MB"
            )

    st.divider()

    st.markdown("#### Classification Report")

    all_reports = evaluation.get(
        "all_models_classification_reports",
        {},
    )

    champion_report = all_reports.get(
        champion_name,
        {},
    )

    if champion_report:

        report_df = pd.DataFrame(
            champion_report
        ).T

        st.dataframe(
            report_df,
            width="stretch",
        )

    else:

        st.info(
            "Classification report is not available."
        )

    st.divider()

    st.markdown("#### Model Comparison")

    all_models = metrics.get(
        "models",
        {},
    )

    comparison_rows = []

    if isinstance(all_models, dict):

        for model_name, model_data in all_models.items():

            if not isinstance(model_data, dict):
                continue

            comparison_rows.append({
                "Model": model_name,
                "Test Accuracy": percentage(
                    model_data.get("test_accuracy"),
                    already_percentage=True,
                ),
                "Precision": percentage(
                    model_data.get("precision_macro")
                ),
                "Recall": percentage(
                    model_data.get("recall_macro")
                ),
                "F1 Score": percentage(
                    model_data.get("f1_macro")
                ),
                "Champion": (
                    "Yes"
                    if model_data.get("is_champion")
                    else "No"
                ),
            })

    if comparison_rows:

        comparison_df = pd.DataFrame(
            comparison_rows
        )

        st.dataframe(
            comparison_df,
            width="stretch",
            hide_index=True,
        )

    else:

        st.info(
            "Model comparison data is not available."
        )


# ==========================================================
# TAB 3: DRIFT MONITORING
# ==========================================================

with tab_drift:

    st.subheader("Production Data Drift Monitoring")

    st.caption(
        "Monitor changes in production customer data "
        "compared with training data."
    )

    current_logs = load_inference_logs()

    # ------------------------------------------------------
    # PRODUCTION RECORD COUNT
    # ------------------------------------------------------

    st.metric(
        "Production Inferences Logged",
        len(current_logs),
    )

    st.divider()

    if current_logs.empty:

        st.info(
            "No production records available. "
            "Make predictions in Live Inference first."
        )

    elif reference_df.empty:

        st.error(
            "Reference training data is unavailable. "
            "Unable to perform drift analysis."
        )

    elif st.button(
        "Run Drift Analysis",
        type="primary",
        width="content",
    ):

        try:

            current_data = current_logs[
                FEATURES
            ].copy()

            drift_report = analyze_drift(
                reference_df[FEATURES].copy(),
                current_data,
            )

            st.session_state["drift_report"] = drift_report

        except Exception as error:

            st.error(
                f"Drift analysis failed: {error}"
            )

    # ------------------------------------------------------
    # DRIFT ANALYSIS RESULTS
    # ------------------------------------------------------

    if "drift_report" in st.session_state:

        report = st.session_state["drift_report"]

        st.divider()

        st.markdown("### Drift Analysis Results")

        if report["dataset_drift_detected"]:

            st.error(
                "Data drift detected"
            )

        else:

            st.success(
                "No significant data drift detected"
            )

        # --------------------------------------------------
        # SUMMARY CARDS
        # --------------------------------------------------

        col1, col2, col3 = st.columns(3)

        with col1:

            st.metric(
                "Drifted Features",
                report["drifted_features"],
            )

        with col2:

            st.metric(
                "Total Features",
                report["total_features"],
            )

        with col3:

            st.metric(
                "Drift Share",
                f"{report['drift_share_pct']:.2f}%",
            )

        st.divider()

        # --------------------------------------------------
        # FEATURE-LEVEL ANALYSIS
        # --------------------------------------------------

        st.markdown("### Feature-Level Analysis")

        feature_rows = []

        for feature, details in report["features"].items():

            feature_rows.append({
                "Feature": feature,
                "Status": (
                    "DRIFT"
                    if details["drift_detected"]
                    else "HEALTHY"
                ),
                "P-Value": details["p_value"],
                "Test Statistic": details["statistic"],
                "Reference Mean": details["reference_mean"],
                "Production Mean": details["current_mean"],
                "Mean Shift": details["mean_shift"],
            })

        if feature_rows:

            feature_df = pd.DataFrame(
                feature_rows
            )

            st.dataframe(
                feature_df,
                width="stretch",
                hide_index=True,
                column_config={
                    "P-Value": st.column_config.NumberColumn(
                        format="%.6f",
                    ),
                    "Test Statistic": st.column_config.NumberColumn(
                        format="%.4f",
                    ),
                    "Reference Mean": st.column_config.NumberColumn(
                        format="%.3f",
                    ),
                    "Production Mean": st.column_config.NumberColumn(
                        format="%.3f",
                    ),
                    "Mean Shift": st.column_config.NumberColumn(
                        format="%.3f",
                    ),
                },
            )

        else:

            st.info(
                "No feature-level results available."
            )

        st.caption(
            "Numerical features use the Kolmogorov-Smirnov test. "
            "Categorical features use the Chi-square test. "
            "A feature is marked as drifted when its p-value is below 0.05."
        )

    elif not current_logs.empty:

        if len(current_logs) < 30:

            st.caption(
                "Note: Drift analysis can run with the available records, "
                "but results from small production samples may be less reliable."
            )

    # ------------------------------------------------------
    # RECENT PRODUCTION INFERENCES
    # ------------------------------------------------------

    st.divider()

    st.markdown("### Recent Production Inferences")

    latest_logs = load_inference_logs()

    if not latest_logs.empty:

        st.dataframe(
            latest_logs.tail(20).iloc[::-1],
            width="stretch",
            hide_index=True,
        )

    else:

        st.info(
            "No inference logs available."
        )
