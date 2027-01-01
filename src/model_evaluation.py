
"""Evaluate all six trained models on the untouched test dataset.

The champion is selected in model_building.py using training data
and cross-validation only.

Test results are used for reporting and MLflow logging only.
They never change the selected champion.
"""

from pathlib import Path
import json
import os
import time

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    f1_score,
)


# ---------------------------------------------------------
# Paths and settings
# ---------------------------------------------------------

X_TEST_PATH = Path("data/processed/X_test.csv")
Y_TEST_PATH = Path("data/processed/y_test.csv")

MODELS_DIR = Path("models")
SELECTION_PATH = Path("reports/model_selection.json")

METRICS_PATH = Path("reports/metrics.json")
DETAILS_PATH = Path("reports/evaluation_details.json")
COMPARISON_CSV_PATH = Path("reports/model_comparison.csv")

TARGET = "Churn"

MODEL_IDS = {
    "LogisticRegression": 1,
    "DecisionTree": 2,
    "SVM": 3,
    "GaussianNB": 4,
    "RandomForest": 5,
    "GradientBoosting": 6,
}

TEST_TIME_REPEATS = 5


# ---------------------------------------------------------
# Evaluate one model
# ---------------------------------------------------------

def evaluate_model(model, preprocessor, X_test, y_test):

    # Transform raw test data using the fitted training preprocessor.
    X_transformed = preprocessor.transform(X_test)

    # Measure prediction time on the complete test dataset.
    elapsed_times = []

    for _ in range(TEST_TIME_REPEATS):

        start_time = time.perf_counter()

        predictions = model.predict(X_transformed)

        elapsed = time.perf_counter() - start_time

        elapsed_times.append(elapsed * 1000)

    test_time = float(np.median(elapsed_times))

    # Use predictions from the final repetition.
    accuracy = accuracy_score(y_test, predictions) * 100

    test_metrics = {
        "test_accuracy": float(accuracy),
        "test_time": test_time,
        "precision": float(
            precision_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
    }

    return test_metrics, predictions


# ---------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------

def main():

    # -----------------------------------------------------
    # Load configuration
    # -----------------------------------------------------

    with open("params.yaml", "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    # -----------------------------------------------------
    # Load untouched test data
    # -----------------------------------------------------

    X_test = pd.read_csv(X_TEST_PATH)

    y_test = pd.read_csv(Y_TEST_PATH)[TARGET]

    if len(X_test) != len(y_test):
        raise ValueError(
            "X_test and y_test have different row counts."
        )

    # -----------------------------------------------------
    # Load champion selection information
    # -----------------------------------------------------

    with open(SELECTION_PATH, "r", encoding="utf-8") as file:
        selection = json.load(file)

    champion_name = selection["champion_model"]

    print("\nStarting model evaluation...\n")
    print(f"Previously selected champion: {champion_name}")

    # -----------------------------------------------------
    # MLflow configuration
    # -----------------------------------------------------

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(config["experiment_name"])

    all_results = {}
    all_classification_reports = {}

    # -----------------------------------------------------
    # Evaluate all six models
    # -----------------------------------------------------

    for model_name, model_id in MODEL_IDS.items():

        print(f"\nEvaluating {model_name} (ID: {model_id})")

        model_dir = MODELS_DIR / model_name

        model_path = model_dir / "model.pkl"
        preprocessor_path = model_dir / "preprocessor.pkl"
        metadata_path = model_dir / "metadata.json"

        # Check required artifacts.
        for path in [
            model_path,
            preprocessor_path,
            metadata_path,
        ]:
            if not path.exists():
                raise FileNotFoundError(
                    f"Required artifact not found: {path}"
                )

        # Load the trained estimator and fitted preprocessor.
        model = joblib.load(model_path)
        preprocessor = joblib.load(preprocessor_path)

        # Load training information from model building.
        with open(metadata_path, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        train_accuracy = float(metadata["train_accuracy"])
        train_time = float(metadata["train_time"])
        model_size = float(metadata["model_size"])

        # Evaluate on the untouched test data.
        test_metrics, predictions = evaluate_model(
            model,
            preprocessor,
            X_test,
            y_test,
        )

        test_accuracy = test_metrics["test_accuracy"]
        test_time = test_metrics["test_time"]

        # Final train-test accuracy gap in percentage points.
        accuracy_gap = abs(
            train_accuracy - test_accuracy
        )

        # -------------------------------------------------
        # Save results
        # -------------------------------------------------

        result = {
            "model_id": int(model_id),
            "model_name": model_name,
            "train_accuracy": train_accuracy,
            "test_accuracy": test_accuracy,
            "accuracy_gap": accuracy_gap,
            "train_time": train_time,
            "test_time": test_time,
            "model_size": model_size,
            "precision_macro": test_metrics["precision"],
            "recall_macro": test_metrics["recall"],
            "f1_macro": test_metrics["f1"],
            "is_champion": model_name == champion_name,
        }

        all_results[model_name] = result

        all_classification_reports[model_name] = (
            classification_report(
                y_test,
                predictions,
                output_dict=True,
                zero_division=0,
            )
        )

        # -------------------------------------------------
        # MLflow evaluation run
        # -------------------------------------------------

        with mlflow.start_run(
            run_name=f"{model_name}_evaluation"
        ):

            mlflow.set_tag(
                "run_type",
                "model_evaluation",
            )

            mlflow.set_tag(
                "model_name",
                model_name,
            )

            mlflow.set_tag(
                "is_champion",
                str(model_name == champion_name),
            )

            # Model ID is the integer parameter.
            mlflow.log_param(
                "model_id",
                int(model_id),
            )

            # The six requested comparison metrics.
            mlflow.log_metrics({
                "train_accuracy": train_accuracy,
                "test_accuracy": test_accuracy,
                "accuracy_gap": accuracy_gap,
                "train_time": train_time,
                "test_time": test_time,
                "model_size": model_size,
            })

            # Additional classification metrics.
            mlflow.log_metrics({
                "precision_macro": test_metrics["precision"],
                "recall_macro": test_metrics["recall"],
                "f1_macro": test_metrics["f1"],
            })

            # -------------------------------------------------
            # NEW: Log model artifacts to evaluation run
            # -------------------------------------------------

            mlflow.log_artifacts(
                str(model_dir),
                artifact_path="model_artifacts",
            )

        print(
            f"{model_name}: "
            f"Train accuracy={train_accuracy:.2f}% | "
            f"Test accuracy={test_accuracy:.2f}% | "
            f"Gap={accuracy_gap:.2f} pp | "
            f"Train time={train_time:.3f}s | "
            f"Test time={test_time:.3f}ms | "
            f"Size={model_size:.3f} MB"
        )

    # -----------------------------------------------------
    # Save evaluation metrics
    # -----------------------------------------------------

    METRICS_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metrics_output = {
        "champion_model": champion_name,
        "models": all_results,
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics_output, file, indent=4)

    # -----------------------------------------------------
    # Save detailed classification reports
    # -----------------------------------------------------

    details_output = {
        "champion_model": champion_name,
        "selection_policy": selection["selection_policy"],
        "all_models_classification_reports": (
            all_classification_reports
        ),
    }

    with open(DETAILS_PATH, "w", encoding="utf-8") as file:
        json.dump(details_output, file, indent=4)

    # -----------------------------------------------------
    # Save comparison CSV
    # -----------------------------------------------------

    comparison_df = pd.DataFrame(
        list(all_results.values())
    )

    comparison_df.to_csv(
        COMPARISON_CSV_PATH,
        index=False,
    )

    # -----------------------------------------------------
    # Final output
    # -----------------------------------------------------

    champion_result = all_results[champion_name]

    print("\n" + "=" * 55)
    print("MODEL EVALUATION COMPLETED")
    print("=" * 55)

    print(f"\nChampion model: {champion_name}")

    print(
        f"Train accuracy: "
        f"{champion_result['train_accuracy']:.2f}%"
    )

    print(
        f"Test accuracy: "
        f"{champion_result['test_accuracy']:.2f}%"
    )

    print(
        f"Accuracy gap: "
        f"{champion_result['accuracy_gap']:.2f} percentage points"
    )

    print(
        f"Train time: "
        f"{champion_result['train_time']:.3f} seconds"
    )

    print(
        f"Test time: "
        f"{champion_result['test_time']:.3f} milliseconds"
    )

    print(
        f"Model size: "
        f"{champion_result['model_size']:.3f} MB"
    )

    print("\nSaved reports:")
    print(f"- {METRICS_PATH}")
    print(f"- {DETAILS_PATH}")
    print(f"- {COMPARISON_CSV_PATH}")

    print("\nChampion selection was not changed.")


if __name__ == "__main__":
    main()
