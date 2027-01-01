"""Train six classification models, tune them with Optuna,
select a champion using training/CV results, and log to MLflow.

This file NEVER reads the test dataset.
Test metrics are calculated later in model_evaluation.py.
"""

from pathlib import Path
from importlib.metadata import version
import json
import os
import shutil
import time
import warnings

os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import yaml

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ---------------------------------------------------------
# Paths and settings
# ---------------------------------------------------------

CONFIG_PATH = Path("params.yaml")

X_TRAIN_PATH = Path("data/processed/X_train.csv")
Y_TRAIN_PATH = Path("data/processed/y_train.csv")

MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

SELECTION_PATH = REPORTS_DIR / "model_selection.json"
COMPARISON_CSV_PATH = REPORTS_DIR / "model_comparison.csv"
COMPARISON_MD_PATH = REPORTS_DIR / "model_comparison.md"

TARGET = "Churn"

NUMERIC_FEATURES = [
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

MODEL_IDS = {
    "LogisticRegression": 1,
    "DecisionTree": 2,
    "SVM": 3,
    "GaussianNB": 4,
    "RandomForest": 5,
    "GradientBoosting": 6,
}


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

def load_config():

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    required_keys = [
        "random_state",
        "cv_folds",
        "n_trials",
        "experiment_name",
        "model_params",
        "selection",
        "measurement",
    ]

    for key in required_keys:

        if key not in config:
            raise ValueError(f"Missing configuration: {key}")

    for model_name in MODEL_IDS:

        if model_name not in config["model_params"]:
            raise ValueError(
                f"Missing model configuration: {model_name}"
            )

    return config


# ---------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------

def build_preprocessor(scaler_type):

    if scaler_type == "standard":
        scaler = StandardScaler()

    elif scaler_type == "minmax":
        scaler = MinMaxScaler()

    else:
        raise ValueError(f"Unsupported scaler: {scaler_type}")

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", scaler),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    return preprocessor


# ---------------------------------------------------------
# Optuna parameter suggestions
# ---------------------------------------------------------

def suggest_params(trial, model_name, config):

    model_config = config["model_params"][model_name]

    scaler_type = trial.suggest_categorical(
        "scaler_type",
        ["standard", "minmax"],
    )

    params = {}

    if model_name == "LogisticRegression":

        params["C"] = trial.suggest_float(
            "C",
            model_config["C"]["min"],
            model_config["C"]["max"],
            log=True,
        )

        params["penalty"] = trial.suggest_categorical(
            "penalty",
            model_config["penalty"],
        )

        params["class_weight"] = trial.suggest_categorical(
            "class_weight",
            model_config["class_weight"],
        )

    elif model_name == "DecisionTree":

        params["criterion"] = trial.suggest_categorical(
            "criterion",
            model_config["criterion"],
        )

        params["max_depth"] = trial.suggest_int(
            "max_depth",
            model_config["max_depth"]["min"],
            model_config["max_depth"]["max"],
        )

        params["min_samples_split"] = trial.suggest_int(
            "min_samples_split",
            model_config["min_samples_split"]["min"],
            model_config["min_samples_split"]["max"],
        )

        params["min_samples_leaf"] = trial.suggest_int(
            "min_samples_leaf",
            model_config["min_samples_leaf"]["min"],
            model_config["min_samples_leaf"]["max"],
        )

        params["max_features"] = trial.suggest_categorical(
            "max_features",
            model_config["max_features"],
        )

    elif model_name == "SVM":

        params["C"] = trial.suggest_float(
            "C",
            model_config["C"]["min"],
            model_config["C"]["max"],
            log=True,
        )

        params["class_weight"] = trial.suggest_categorical(
            "class_weight",
            model_config["class_weight"],
        )

    elif model_name == "GaussianNB":

        params["var_smoothing"] = trial.suggest_float(
            "var_smoothing",
            model_config["var_smoothing"]["min"],
            model_config["var_smoothing"]["max"],
            log=True,
        )

    elif model_name == "RandomForest":

        params["n_estimators"] = trial.suggest_int(
            "n_estimators",
            model_config["n_estimators"]["min"],
            model_config["n_estimators"]["max"],
            step=model_config["n_estimators"]["step"],
        )

        params["criterion"] = trial.suggest_categorical(
            "criterion",
            model_config["criterion"],
        )

        params["max_depth"] = trial.suggest_int(
            "max_depth",
            model_config["max_depth"]["min"],
            model_config["max_depth"]["max"],
        )

        params["min_samples_split"] = trial.suggest_int(
            "min_samples_split",
            model_config["min_samples_split"]["min"],
            model_config["min_samples_split"]["max"],
        )

        params["min_samples_leaf"] = trial.suggest_int(
            "min_samples_leaf",
            model_config["min_samples_leaf"]["min"],
            model_config["min_samples_leaf"]["max"],
        )

        params["max_features"] = trial.suggest_categorical(
            "max_features",
            model_config["max_features"],
        )

        params["bootstrap"] = trial.suggest_categorical(
            "bootstrap",
            model_config["bootstrap"],
        )

    elif model_name == "GradientBoosting":

        params["n_estimators"] = trial.suggest_int(
            "n_estimators",
            model_config["n_estimators"]["min"],
            model_config["n_estimators"]["max"],
            step=model_config["n_estimators"]["step"],
        )

        params["learning_rate"] = trial.suggest_float(
            "learning_rate",
            model_config["learning_rate"]["min"],
            model_config["learning_rate"]["max"],
            log=True,
        )

        params["max_depth"] = trial.suggest_int(
            "max_depth",
            model_config["max_depth"]["min"],
            model_config["max_depth"]["max"],
        )

        params["min_samples_split"] = trial.suggest_int(
            "min_samples_split",
            model_config["min_samples_split"]["min"],
            model_config["min_samples_split"]["max"],
        )

        params["min_samples_leaf"] = trial.suggest_int(
            "min_samples_leaf",
            model_config["min_samples_leaf"]["min"],
            model_config["min_samples_leaf"]["max"],
        )

        params["max_features"] = trial.suggest_categorical(
            "max_features",
            model_config["max_features"],
        )

        params["subsample"] = trial.suggest_float(
            "subsample",
            model_config["subsample"]["min"],
            model_config["subsample"]["max"],
        )

    return scaler_type, params


# ---------------------------------------------------------
# Model creation
# ---------------------------------------------------------

def build_estimator(model_name, params, config):

    random_state = config["random_state"]

    if model_name == "LogisticRegression":

        model_config = config["model_params"][model_name]

        return LogisticRegression(
            **params,
            solver=model_config["solver"],
            max_iter=model_config["max_iter"],
            random_state=random_state,
        )

    if model_name == "DecisionTree":

        return DecisionTreeClassifier(
            **params,
            random_state=random_state,
        )

    if model_name == "SVM":

        model_config = config["model_params"][model_name]

        return LinearSVC(
            **params,
            max_iter=model_config["max_iter"],
            random_state=random_state,
        )

    if model_name == "GaussianNB":

        return GaussianNB(**params)

    if model_name == "RandomForest":

        return RandomForestClassifier(
            **params,
            random_state=random_state,
            n_jobs=-1,
        )

    if model_name == "GradientBoosting":

        return GradientBoostingClassifier(
            **params,
            random_state=random_state,
        )

    raise ValueError(f"Unknown model: {model_name}")


def build_pipeline(model_name, params, scaler_type, config):

    preprocessor = build_preprocessor(scaler_type)
    estimator = build_estimator(model_name, params, config)

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


# ---------------------------------------------------------
# Model measurements
# ---------------------------------------------------------

def measure_training_time(
    model_name,
    params,
    scaler_type,
    X_train,
    y_train,
    config,
):

    repeats = config["measurement"]["training_time_repeats"]

    elapsed_times = []
    fitted_pipeline = None

    for _ in range(repeats):

        pipeline = build_pipeline(
            model_name,
            params,
            scaler_type,
            config,
        )

        start_time = time.perf_counter()

        pipeline.fit(X_train, y_train)

        elapsed = time.perf_counter() - start_time

        elapsed_times.append(elapsed)
        fitted_pipeline = pipeline

    median_time = float(np.median(elapsed_times))

    return fitted_pipeline, median_time


def measure_prediction_time_ms(
    pipeline,
    X_train,
    config,
):

    sample_count = min(
        config["measurement"]["prediction_n_samples"],
        len(X_train),
    )

    repeats = config["measurement"]["prediction_repeats"]

    sample = X_train.iloc[:sample_count]

    pipeline.predict(sample)

    elapsed_times = []

    for _ in range(repeats):

        start_time = time.perf_counter()

        pipeline.predict(sample)

        elapsed = time.perf_counter() - start_time

        milliseconds_per_row = (
            elapsed / sample_count
        ) * 1000

        elapsed_times.append(milliseconds_per_row)

    return float(np.median(elapsed_times))


def get_model_size_mb(model_path, preprocessor_path):

    total_bytes = (
        model_path.stat().st_size
        + preprocessor_path.stat().st_size
    )

    return total_bytes / (1024 * 1024)


# ---------------------------------------------------------
# Artifact saving
# ---------------------------------------------------------

def save_requirements(requirements_path):

    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "joblib",
    ]

    with open(requirements_path, "w", encoding="utf-8") as file:

        for package in packages:

            file.write(
                f"{package}=={version(package)}\n"
            )


def save_model_artifacts(
    model_name,
    model_id,
    fitted_pipeline,
    train_accuracy,
    train_time,
    model_size,
    cv_train_accuracy,
    cv_validation_accuracy,
    cv_accuracy_gap,
    scaler_type,
    best_params,
):

    model_dir = MODELS_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "model.pkl"
    preprocessor_path = model_dir / "preprocessor.pkl"
    requirements_path = model_dir / "requirements.txt"
    metadata_path = model_dir / "metadata.json"

    estimator = fitted_pipeline.named_steps["model"]
    preprocessor = fitted_pipeline.named_steps["preprocessor"]

    joblib.dump(estimator, model_path)
    joblib.dump(preprocessor, preprocessor_path)

    save_requirements(requirements_path)

    metadata = {
        "model_name": model_name,
        "model_id": int(model_id),
        "scaler_type": scaler_type,
        "best_params": best_params,
        "train_accuracy": train_accuracy,
        "train_time": train_time,
        "model_size": model_size,
        "cv_train_accuracy": cv_train_accuracy,
        "cv_validation_accuracy": cv_validation_accuracy,
        "cv_accuracy_gap": cv_accuracy_gap,
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    return {
        "model_path": model_path,
        "preprocessor_path": preprocessor_path,
        "requirements_path": requirements_path,
        "metadata_path": metadata_path,
    }


# ---------------------------------------------------------
# Champion selection
# ---------------------------------------------------------

def normalise(values):

    values = np.asarray(values, dtype=float)

    minimum = values.min()
    maximum = values.max()

    if np.isclose(minimum, maximum):
        return np.zeros(len(values))

    return (values - minimum) / (maximum - minimum)


def select_champion(results, selection_config):

    max_gap = selection_config["max_accuracy_gap_pct"]
    accuracy_tolerance = selection_config["accuracy_tolerance_pct"]

    eligible = [
        result
        for result in results
        if result["cv_accuracy_gap"] < max_gap
    ]

    if not eligible:

        fallback = selection_config["fallback_if_none_eligible"]

        if fallback != "smallest_gap":
            raise ValueError(
                "No model meets the accuracy-gap requirement."
            )

        eligible = sorted(
            results,
            key=lambda result: result["cv_accuracy_gap"],
        )[:1]

    best_accuracy = max(
        result["cv_validation_accuracy"]
        for result in eligible
    )

    finalists = [
        result
        for result in eligible
        if (
            best_accuracy - result["cv_validation_accuracy"]
        ) <= accuracy_tolerance
    ]

    weights = selection_config["weights"]

    size_costs = normalise([
        result["model_size"]
        for result in finalists
    ])

    training_costs = normalise([
        result["train_time"]
        for result in finalists
    ])

    prediction_costs = normalise([
        result["prediction_time_ms"]
        for result in finalists
    ])

    for index, result in enumerate(finalists):

        result["selection_score"] = (
            weights["model_size_mb"] * size_costs[index]
            + weights["training_time_seconds"] * training_costs[index]
            + weights["prediction_time_ms"] * prediction_costs[index]
        )

    finalists.sort(
        key=lambda result: result["selection_score"]
    )

    return finalists[0], finalists


# ---------------------------------------------------------
# Comparison reports
# ---------------------------------------------------------

def write_comparison_reports(results, champion_name):

    df = pd.DataFrame(results)

    df["status"] = df["model_name"].apply(
        lambda name: (
            "CHAMPION" if name == champion_name else "Candidate"
        )
    )

    columns = [
        "model_id",
        "model_name",
        "train_accuracy",
        "cv_validation_accuracy",
        "cv_accuracy_gap",
        "train_time",
        "prediction_time_ms",
        "model_size",
        "selection_score",
        "status",
    ]

    df = df[columns].sort_values("model_id")

    df.to_csv(COMPARISON_CSV_PATH, index=False)

    headers = list(df.columns)

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for _, row in df.iterrows():

        values = []

        for value in row:

            if isinstance(value, (float, np.floating)):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value))

        lines.append("| " + " | ".join(values) + " |")

    COMPARISON_MD_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return df


# ---------------------------------------------------------
# Main training process
# ---------------------------------------------------------

def main():

    config = load_config()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load training data only.
    X_train = pd.read_csv(X_TRAIN_PATH)
    y_train = pd.read_csv(Y_TRAIN_PATH)[TARGET]

    expected_features = NUMERIC_FEATURES + CATEGORICAL_FEATURES

    if list(X_train.columns) != expected_features:

        missing = set(expected_features) - set(X_train.columns)

        if missing:
            raise ValueError(
                f"Missing training features: {missing}"
            )

    if len(X_train) != len(y_train):
        raise ValueError(
            "X_train and y_train have different row counts."
        )

    cv = StratifiedKFold(
        n_splits=config["cv_folds"],
        shuffle=True,
        random_state=config["random_state"],
    )

    mlflow.set_experiment(config["experiment_name"])

    results = []

    print("\nStarting model training...\n")

    # -----------------------------------------------------
    # Train each of the six models
    # -----------------------------------------------------

    for model_name, model_id in MODEL_IDS.items():

        print(f"\nTraining {model_name} (ID: {model_id})")

        with mlflow.start_run(
            run_name=f"{model_name}_training"
        ):

            mlflow.set_tag("run_type", "model_training")
            mlflow.set_tag("model_name", model_name)

            mlflow.log_param("model_id", int(model_id))

            mlflow.log_param(
                "n_trials",
                int(config["n_trials"]),
            )

            mlflow.log_param(
                "cv_folds",
                int(config["cv_folds"]),
            )

            mlflow.log_param(
                "random_state",
                int(config["random_state"]),
            )

            # ---------------------------------------------
            # Optuna objective
            # ---------------------------------------------

            def objective(trial):

                scaler_type, params = suggest_params(
                    trial,
                    model_name,
                    config,
                )

                pipeline = build_pipeline(
                    model_name,
                    params,
                    scaler_type,
                    config,
                )

                scores = cross_validate(
                    pipeline,
                    X_train,
                    y_train,
                    cv=cv,
                    scoring="accuracy",
                    return_train_score=True,
                    n_jobs=1,
                )

                cv_train_accuracy = (
                    float(np.mean(scores["train_score"])) * 100
                )

                cv_validation_accuracy = (
                    float(np.mean(scores["test_score"])) * 100
                )

                cv_accuracy_gap = abs(
                    cv_train_accuracy - cv_validation_accuracy
                )

                trial.set_user_attr(
                    "scaler_type",
                    scaler_type,
                )

                trial.set_user_attr(
                    "cv_train_accuracy",
                    cv_train_accuracy,
                )

                trial.set_user_attr(
                    "cv_validation_accuracy",
                    cv_validation_accuracy,
                )

                trial.set_user_attr(
                    "cv_accuracy_gap",
                    cv_accuracy_gap,
                )

                with mlflow.start_run(
                    run_name=f"{model_name}_trial_{trial.number}",
                    nested=True,
                ):

                    mlflow.set_tag(
                        "run_type",
                        "optuna_trial",
                    )

                    mlflow.set_tag(
                        "model_name",
                        model_name,
                    )

                    mlflow.log_param(
                        "model_id",
                        int(model_id),
                    )

                    mlflow.log_param(
                        "scaler_type",
                        scaler_type,
                    )

                    for param_name, param_value in params.items():

                        mlflow.log_param(
                            param_name,
                            (
                                "None"
                                if param_value is None
                                else str(param_value)
                            ),
                        )

                    mlflow.log_metrics({
                        "cv_train_accuracy": cv_train_accuracy,
                        "cv_validation_accuracy": cv_validation_accuracy,
                        "cv_accuracy_gap": cv_accuracy_gap,
                    })

                objective_score = cv_validation_accuracy

                if config["selection"]["gap_penalty_in_search"]:

                    penalty_weight = config["selection"][
                        "gap_penalty_weight"
                    ]

                    objective_score -= (
                        penalty_weight * cv_accuracy_gap
                    )

                return objective_score

            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(
                    seed=config["random_state"]
                ),
            )

            search_start = time.perf_counter()

            study.optimize(
                objective,
                n_trials=config["n_trials"],
            )

            search_time = (
                time.perf_counter() - search_start
            )

            # ---------------------------------------------
            # Get best trial results
            # ---------------------------------------------

            best_trial = study.best_trial

            best_scaler_type = best_trial.user_attrs[
                "scaler_type"
            ]

            best_cv_train_accuracy = best_trial.user_attrs[
                "cv_train_accuracy"
            ]

            best_cv_validation_accuracy = best_trial.user_attrs[
                "cv_validation_accuracy"
            ]

            best_cv_accuracy_gap = best_trial.user_attrs[
                "cv_accuracy_gap"
            ]

            best_params = dict(best_trial.params)
            best_params.pop("scaler_type", None)

            # ---------------------------------------------
            # Fit final model on all training data
            # ---------------------------------------------

            fitted_pipeline, train_time = measure_training_time(
                model_name,
                best_params,
                best_scaler_type,
                X_train,
                y_train,
                config,
            )

            train_predictions = fitted_pipeline.predict(X_train)

            train_accuracy = (
                accuracy_score(y_train, train_predictions) * 100
            )

            prediction_time_ms = measure_prediction_time_ms(
                fitted_pipeline,
                X_train,
                config,
            )

            # ---------------------------------------------
            # Save separate estimator and preprocessor
            # ---------------------------------------------

            artifact_paths = save_model_artifacts(
                model_name=model_name,
                model_id=model_id,
                fitted_pipeline=fitted_pipeline,
                train_accuracy=train_accuracy,
                train_time=train_time,
                model_size=0.0,
                cv_train_accuracy=best_cv_train_accuracy,
                cv_validation_accuracy=best_cv_validation_accuracy,
                cv_accuracy_gap=best_cv_accuracy_gap,
                scaler_type=best_scaler_type,
                best_params=best_params,
            )

            model_size = get_model_size_mb(
                artifact_paths["model_path"],
                artifact_paths["preprocessor_path"],
            )

            # Update metadata with actual artifact size.
            metadata_path = artifact_paths["metadata_path"]

            with open(metadata_path, "r", encoding="utf-8") as file:
                metadata = json.load(file)

            metadata["model_size"] = model_size

            with open(metadata_path, "w", encoding="utf-8") as file:
                json.dump(metadata, file, indent=4)

            # ---------------------------------------------
            # MLflow training metrics
            # ---------------------------------------------

            mlflow.log_metrics({
                "train_accuracy": train_accuracy,
                "train_time": train_time,
                "model_size": model_size,
                "cv_train_accuracy": best_cv_train_accuracy,
                "cv_validation_accuracy": best_cv_validation_accuracy,
                "cv_accuracy_gap": best_cv_accuracy_gap,
                "prediction_time_ms": prediction_time_ms,
                "search_time_seconds": search_time,
            })

            mlflow.log_param(
                "scaler_type",
                best_scaler_type,
            )

            for param_name, param_value in best_params.items():

                mlflow.log_param(
                    param_name,
                    (
                        "None"
                        if param_value is None
                        else str(param_value)
                    ),
                )

            # ---------------------------------------------
            # Log individual model files to MLflow run
            # ---------------------------------------------

            mlflow.log_artifacts(
                str(MODELS_DIR / model_name),
                artifact_path="model_artifacts",
            )

            # ---------------------------------------------
            # Log fitted pipeline as an MLflow Logged Model
            # ---------------------------------------------

            mlflow.sklearn.log_model(
                sk_model=fitted_pipeline,
                name=f"{model_name}_model",
                skops_trusted_types=['numpy.dtype','sklearn.tree._tree.Tree'],
            )

            result = {
                "model_id": model_id,
                "model_name": model_name,
                "train_accuracy": train_accuracy,
                "train_time": train_time,
                "model_size": model_size,
                "prediction_time_ms": prediction_time_ms,
                "cv_train_accuracy": best_cv_train_accuracy,
                "cv_validation_accuracy": best_cv_validation_accuracy,
                "cv_accuracy_gap": best_cv_accuracy_gap,
                "scaler_type": best_scaler_type,
                "best_params": best_params,
                "search_time_seconds": search_time,
                "artifact_paths": {
                    key: str(value)
                    for key, value in artifact_paths.items()
                },
            }

            results.append(result)

            print(
                f"{model_name}: "
                f"Train accuracy={train_accuracy:.2f}% | "
                f"CV validation={best_cv_validation_accuracy:.2f}% | "
                f"CV gap={best_cv_accuracy_gap:.2f}% | "
                f"Train time={train_time:.3f}s | "
                f"Size={model_size:.3f} MB"
            )

    # -----------------------------------------------------
    # Select champion using training/CV results only
    # -----------------------------------------------------

    champion, finalists = select_champion(
        results,
        config["selection"],
    )

    champion_name = champion["model_name"]

    print(f"\nChampion model: {champion_name}")

    # -----------------------------------------------------
    # Save champion estimator and preprocessor separately
    # -----------------------------------------------------

    champion_dir = MODELS_DIR / champion_name

    shutil.copy2(
        champion_dir / "model.pkl",
        MODELS_DIR / "model.pkl",
    )

    shutil.copy2(
        champion_dir / "preprocessor.pkl",
        MODELS_DIR / "preprocessor.pkl",
    )

    shutil.copy2(
        champion_dir / "requirements.txt",
        MODELS_DIR / "requirements.txt",
    )

    shutil.copy2(
        champion_dir / "metadata.json",
        MODELS_DIR / "metadata.json",
    )

    # -----------------------------------------------------
    # Save selection report
    # -----------------------------------------------------

    selection_report = {
        "champion_model": champion_name,
        "champion_model_id": int(champion["model_id"]),
        "selection_policy": config["selection"],
        "finalists": [
            {
                "model_id": int(result["model_id"]),
                "model_name": result["model_name"],
                "cv_validation_accuracy": result[
                    "cv_validation_accuracy"
                ],
                "cv_accuracy_gap": result["cv_accuracy_gap"],
                "model_size": result["model_size"],
                "train_time": result["train_time"],
                "prediction_time_ms": result["prediction_time_ms"],
                "selection_score": result["selection_score"],
            }
            for result in finalists
        ],
    }

    with open(SELECTION_PATH, "w", encoding="utf-8") as file:
        json.dump(selection_report, file, indent=4)

    write_comparison_reports(
        results,
        champion_name,
    )

    # -----------------------------------------------------
    # Log champion selection run
    # -----------------------------------------------------

    with mlflow.start_run(
        run_name="Champion_Selection"
    ):

        mlflow.set_tag(
            "run_type",
            "champion_selection",
        )

        mlflow.set_tag(
            "model_name",
            champion_name,
        )

        mlflow.log_param(
            "model_id",
            int(champion["model_id"]),
        )

        mlflow.log_metrics({
            "train_accuracy": champion["train_accuracy"],
            "train_time": champion["train_time"],
            "model_size": champion["model_size"],
            "cv_train_accuracy": champion["cv_train_accuracy"],
            "cv_validation_accuracy": champion[
                "cv_validation_accuracy"
            ],
            "cv_accuracy_gap": champion["cv_accuracy_gap"],
            "prediction_time_ms": champion["prediction_time_ms"],
        })

        mlflow.log_artifact(str(SELECTION_PATH))
        mlflow.log_artifact(str(COMPARISON_CSV_PATH))
        mlflow.log_artifact(str(COMPARISON_MD_PATH))

        mlflow.log_artifact(
            str(MODELS_DIR / "model.pkl"),
            artifact_path="champion",
        )

        mlflow.log_artifact(
            str(MODELS_DIR / "preprocessor.pkl"),
            artifact_path="champion",
        )

    # -----------------------------------------------------
    # Final output
    # -----------------------------------------------------

    print("\nModel building completed successfully!")

    print("\nChampion:")
    print(f"Model: {champion_name}")
    print(f"Model ID: {champion['model_id']}")

    print(
        f"Training accuracy: "
        f"{champion['train_accuracy']:.2f}%"
    )

    print(
        f"CV validation accuracy: "
        f"{champion['cv_validation_accuracy']:.2f}%"
    )

    print(f"Model size: {champion['model_size']:.3f} MB")
    print(f"Training time: {champion['train_time']:.3f} seconds")

    print("\nSaved files:")
    print(f"- {MODELS_DIR}/")
    print(f"- {SELECTION_PATH}")
    print(f"- {COMPARISON_CSV_PATH}")
    print(f"- {COMPARISON_MD_PATH}")

    print("\nTest data was not used in model building.")


if __name__ == "__main__":
    main()