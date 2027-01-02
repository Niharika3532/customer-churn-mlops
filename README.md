# Customer Churn Prediction – End-to-End MLOps Project

## 1. Project Overview

Customer Churn Prediction is an end-to-end Machine Learning and MLOps project that predicts whether a customer is likely to leave a service.

The project follows a complete machine learning lifecycle, starting from raw data ingestion and preprocessing to model training, evaluation, deployment, and data drift monitoring.

The main objective is not only to build an accurate machine learning model but also to manage the complete ML workflow using MLOps practices.

### Key Objectives

- Build a machine learning pipeline for customer churn prediction.
- Train and compare multiple machine learning algorithms.
- Use Optuna for hyperparameter tuning.
- Track experiments and model performance using MLflow.
- Manage and reproduce pipeline stages using DVC.
- Select the best model using a custom model selection strategy.
- Build an interactive Streamlit application.
- Monitor changes in incoming data using statistical drift detection.
- Automate testing and pipeline execution using GitHub Actions.
- Support conditional model retraining when data drift is detected.

---

## 2. Project Architecture

The project follows this end-to-end workflow:

```text
                  CUSTOMER DATA
                       |
                       v
                 DATA INGESTION
                       |
                       v
               DATA PREPROCESSING
                       |
                       v
              FEATURE ENGINEERING
                       |
                       v
                  MODEL BUILDING
                       |
          +------------+------------+
          |            |            |
          v            v            v
       ML MODELS     OPTUNA       MLFLOW
                     TUNING       TRACKING
          |            |            |
          +------------+------------+
                       |
                       v
                MODEL EVALUATION
                       |
                       v
               CHAMPION SELECTION
                       |
                       v
               MODEL ARTIFACTS
                       |
                       v
              STREAMLIT APPLICATION
                       |
          +------------+------------+
          |            |            |
          v            v            v
       LIVE         MODEL          DATA
     PREDICTION   PERFORMANCE      DRIFT
                       |
                 SYSTEM HEALTH
                       |
                       v
              DEPLOYMENT AND
              MONITORING
                       |
                       v
           SCHEDULED DRIFT CHECK
                       |
              +--------+--------+
              |                 |
          NO DRIFT           DRIFT
              |                 |
              v                 v
        CONTINUE          CONDITIONAL
        MONITORING        RETRAINING
```

**Important:** Optuna and MLflow support the model-building process. They are not separate sequential pipeline stages.

The four Streamlit sections are independent dashboard features. Model Performance does not perform System Health checks.

---

## 3. Dataset Information

The project uses a customer churn dataset containing **64,374 records and 10 columns**.

### Dataset Features

| Feature           | Description                              |
| ----------------- | ---------------------------------------- |
| Age               | Customer age                             |
| Gender            | Customer gender                          |
| Tenure            | Number of months the customer has stayed |
| Usage Frequency   | Frequency of service usage               |
| Support Calls     | Number of customer support calls         |
| Payment Delay     | Number of days of payment delay          |
| Subscription Type | Basic, Standard, or Premium              |
| Contract Length   | Monthly, Quarterly, or Annual            |
| Total Spend       | Total amount spent by the customer       |
| Churn             | Target variable                          |

### Target Variable

- `0` – Customer stays.
- `1` – Customer leaves.

The `CustomerID` and `Last Interaction` columns are not used as model features.

### Dataset Split

The dataset is divided into training and testing sets.

| Dataset       | Records |
| ------------- | ------: |
| Training data |  51,499 |
| Testing data  |  12,875 |
| Total         |  64,374 |

The split uses an 80:20 ratio with a random state of 42.

---

## 4. End-to-End Machine Learning Pipeline

The pipeline is divided into five main stages.

### 4.1 Data Ingestion

**File:** `src/data_ingestion.py`

The raw customer dataset is loaded and prepared for the next pipeline stage.

Responsibilities:

- Read the raw customer dataset.
- Select the required columns.
- Remove unnecessary identifier and interaction columns.
- Save the ingested dataset.

Output:

`data/ingested/customer_churn.csv`

### 4.2 Data Preprocessing

**File:** `src/data_preprocessing.py`

The data is cleaned and divided into training and testing datasets.

Responsibilities:

- Handle duplicate records.
- Prepare the dataset for feature engineering.
- Separate training and testing data.
- Maintain the target variable.

Outputs:

- `data/processed/train.csv`
- `data/processed/test.csv`

### 4.3 Feature Engineering

**File:** `src/feature_engineering.py`

This stage prepares the features for machine learning models.

Responsibilities:

- Separate input features and target variables.
- Identify numerical and categorical features.
- Apply the required preprocessing transformations.
- Prepare training and testing feature datasets.

A **ColumnTransformer** is used to handle numerical and categorical features.

**Final feature count:** 9

Final input features:

```text
Age
Gender
Tenure
Usage Frequency
Support Calls
Payment Delay
Subscription Type
Contract Length
Total Spend
```

Outputs:

- `X_train.csv`
- `X_test.csv`
- `y_train.csv`
- `y_test.csv`

### 4.4 Model Building

**File:** `src/model_building.py`

Six machine learning algorithms are trained and compared.

| Model ID | Algorithm              |
| -------: | ---------------------- |
|        1 | Logistic Regression    |
|        2 | Decision Tree          |
|        3 | Support Vector Machine |
|        4 | Gaussian Naive Bayes   |
|        5 | Random Forest          |
|        6 | Gradient Boosting      |

#### Hyperparameter Tuning – Optuna

Optuna is used to search for suitable hyperparameters for the machine learning models.

Hyperparameter tuning helps identify model configurations that can improve model performance.

#### Experiment Tracking – MLflow

MLflow is used to track machine learning experiments.

It records information such as:

- Model parameters.
- Model performance metrics.
- Training information.
- Experiment runs.
- Model-related artifacts.

This makes it easier to compare different model experiments.

### 4.5 Model Evaluation

**File:** `src/model_evaluation.py`

The trained models are evaluated using performance and efficiency metrics.

The evaluation includes:

- Training accuracy.
- Testing accuracy.
- Accuracy gap.
- Precision.
- Recall.
- F1-score.
- Training time.
- Prediction time.
- Model size.

A custom model selection strategy is used to select the champion model.

The selection considers model accuracy, accuracy gap, model size, training time, and prediction time.

The model with the highest accuracy is not automatically selected. The overall selection criteria are considered.

---

## 5. Model Evaluation Results

The project compares six machine learning models.

| Model                | Test Accuracy |
| -------------------- | ------------: |
| Logistic Regression  |        82.87% |
| Decision Tree        |        99.86% |
| SVM                  |        82.69% |
| Gaussian Naive Bayes |        83.56% |
| Random Forest        |        99.96% |
| Gradient Boosting    |       100.00% |

### Champion Model: Decision Tree

The Decision Tree model was selected as the champion model by the custom model selection strategy.

| Metric            |                           Result |
| ----------------- | -------------------------------: |
| Training Accuracy |                         99.9359% |
| Testing Accuracy  |                         99.8602% |
| Accuracy Gap      |         0.0757 percentage points |
| Training Time     |      Approximately 0.131 seconds |
| Prediction Time   | Approximately 0.568 milliseconds |
| Model Size        |          Approximately 0.0185 MB |

**Why was Decision Tree selected?**

The selection process considers more than just testing accuracy. It also evaluates the difference between training and testing accuracy, model size, training time, and prediction time.

The Decision Tree satisfied the configured selection criteria and was selected as the champion model.

Note: These are the recorded evaluation results from the project run. Very high accuracy should still be validated against independent real-world data before making production performance claims.

---

## 6. MLflow – Experiment Tracking

MLflow is used to track and compare machine learning experiments.

Instead of manually recording model results, MLflow stores experiment information in a central tracking system.

### Information Tracked

- Model parameters.
- Model IDs.
- Training accuracy.
- Testing accuracy.
- Precision, recall, and F1-score.
- Training and prediction time.
- Model artifacts.

### Why MLflow?

- Helps compare multiple model experiments.
- Maintains experiment history.
- Makes model evaluation easier.
- Helps identify the champion model.
- Provides visibility into model parameters and metrics.

The project uses a local SQLite database for MLflow tracking.

---

## 7. DVC – Data and Pipeline Versioning

DVC (Data Version Control) is used to manage and reproduce the machine learning pipeline.

The pipeline stages are defined in `dvc.yaml`.

### DVC Pipeline Stages

1. Data Ingestion
2. Data Preprocessing
3. Feature Engineering
4. Model Building
5. Model Evaluation

The `dvc.lock` file records the pipeline state and stage dependencies.

### Why DVC?

- Tracks pipeline dependencies.
- Helps reproduce pipeline execution.
- Manages generated datasets and model outputs.
- Makes it easier to identify which stages need to run again.
- Keeps the machine learning workflow organized.

### Run the Pipeline

```bash
dvc repro
```

This command executes the pipeline and runs the stages whose dependencies or outputs require updating.

---

## 8. Model Artifact Management

The project saves model artifacts so that the trained model can be reused without training it again every time the application starts.

Each model has its own artifact directory.

Typical model artifacts include:

- `model.pkl` – Trained machine learning model.
- `preprocessor.pkl` – Preprocessing pipeline.
- `metadata.json` – Model information.
- `requirements.txt` – Model-specific dependencies.

The selected champion model and its preprocessor are also copied to the main `models/` directory.

The Streamlit application loads:

```text
models/model.pkl
models/preprocessor.pkl
```

These files are used to process new customer inputs and generate predictions.

---

## 9. Streamlit Application

The project includes an interactive Streamlit dashboard for customer churn prediction and monitoring.

**Live Application:**

[Open Customer Churn Prediction Dashboard](https://customer-churn-mlops-y8fer9vfqfurted7do7uj.streamlit.app/)

The dashboard contains four independent sections.

### 9.1 Live Prediction

This section allows users to enter customer information and predict whether the customer is likely to stay or leave.

The application:

1. Accepts customer input.
2. Applies the saved preprocessing pipeline.
3. Loads the champion model.
4. Generates a churn prediction.
5. Displays the prediction result.

Prediction labels:

- **Stay** – Customer is predicted not to churn.
- **Churn** – Customer is predicted to leave.

### 9.2 Model Performance

This section displays how well the trained machine learning models perform.

It includes:

- Champion model information.
- Training and testing accuracy.
- Precision, recall, and F1-score.
- Model comparison.
- Classification report.
- Other evaluation metrics.

The purpose is to understand and compare predictive model performance.

### 9.3 Data Drift

This section displays information about changes in the input data distribution.

It helps identify whether the incoming data differs from the reference training data.

The dashboard displays the available drift monitoring results and feature-level information.

### 9.4 System Health

This section provides information about the operational readiness of the application and its required components.

It is separate from Model Performance.

**The difference:**

- Model Performance checks how well the model predicts.
- System Health checks whether the application's required components are available and working.

---

## 10. Data Drift Monitoring

**File:** `src/monitor_drift.py`

Data drift occurs when the distribution of current monitoring data changes compared with the reference dataset used during model development.

For example, customer usage patterns or payment delay distributions may change over time.

The project uses statistical tests to identify possible drift.

### Reference Dataset

```text
data/processed/X_train.csv
```

### Statistical Tests

**1. Kolmogorov–Smirnov (KS) Test**

Used for numerical features.

It compares the distributions of the reference and current numerical data.

**2. Chi-Square Test**

Used for categorical features.

It checks whether the distribution of categorical values has changed.

### Drift Thresholds

| Setting                            | Value |
| ---------------------------------- | ----: |
| Statistical significance threshold |  0.05 |
| Dataset drift share threshold      |  0.50 |

The statistical threshold is used to identify feature-level drift.

The dataset drift share threshold determines when the proportion of drifting features is sufficient to flag dataset-level drift.

---

## 11. Automated Drift Monitoring and Conditional Retraining

The project includes a scheduled GitHub Actions workflow for drift monitoring and conditional model retraining.

**Workflow file:**

```text
.github/workflows/scheduled_drift_retrain.yml
```

### Scheduled Execution

The workflow is scheduled to run every Monday at 03:00 UTC.

This corresponds to 08:30 AM IST.

It can also be started manually through GitHub Actions.

### Manual Workflow Inputs

**1. Simulate Drift**

When enabled, the workflow generates sample data with simulated distribution changes to test drift detection.

**2. Force Retrain**

When enabled, the workflow triggers model retraining even if drift is not detected.

### Workflow Process

1. Check out the project repository.
2. Set up the Python environment.
3. Generate sample monitoring data.
4. Run the drift monitoring process.
5. Read the drift detection result.
6. Check whether retraining is required.
7. Run the DVC pipeline when retraining is triggered.
8. Execute automated tests.
9. Validate the model outputs.
10. Commit and push updated project artifacts when the workflow succeeds.
11. Create a GitHub issue when drift is detected.
12. Upload the drift report as a workflow artifact.

### Retraining Conditions

Model retraining is triggered when:

- Data drift is detected, or
- The `force_retrain` option is enabled.

If neither condition is met, the workflow does not trigger retraining.

**Important:** The current scheduled workflow uses generated sample data for monitoring and drift simulation. It does not automatically use live customer inputs from the deployed Streamlit application.

---

## 12. Automated Testing – Pytest

Pytest is used to test the machine learning pipeline and project components.

The tests help verify that important project functionality works as expected.

### Testing Includes

- Data ingestion.
- Data preprocessing.
- Feature engineering.
- Model-related functionality.
- Evaluation and monitoring components.

### Run Tests

```bash
pytest -v
```

**Latest successful test result: 21 tests passed.**

Automated tests are also executed as part of the GitHub Actions workflows.

---

## 13. CI/CD – GitHub Actions

GitHub Actions is used to automate the project's testing and deployment workflow.

The main workflow is:

```text
.github/workflows/main.yml
```

### CI/CD Process

1. A code change is pushed to the `main` branch or a pull request is created.
2. GitHub Actions starts the workflow.
3. The Python environment and dependencies are prepared.
4. The DVC pipeline and automated checks are executed as configured.
5. Pytest tests are run.
6. If the required checks pass on a push to `main`, the deployment workflow updates the `production` branch.

### Branch Strategy

| Branch       | Purpose                    |
| ------------ | -------------------------- |
| `main`       | Development and CI         |
| `production` | Streamlit Cloud deployment |

This separates development changes from the branch used for application deployment.

---

## 14. Production Deployment

The Streamlit application is deployed using Streamlit Community Cloud.

The deployment is connected to the GitHub repository's `production` branch.

### Deployment Flow

```text
          GITHUB REPOSITORY
                  |
                  v
              MAIN BRANCH
                  |
                  v
           CI/CD VALIDATION
                  |
                  v
          PRODUCTION BRANCH
                  |
                  v
        STREAMLIT COMMUNITY CLOUD
                  |
                  v
          LIVE APPLICATION
```

The deployed application loads the champion model and preprocessing artifacts to make customer churn predictions.

**Live Application:**

[https://customer-churn-mlops-y8fer9vfqfurted7do7uj.streamlit.app/](https://customer-churn-mlops-y8fer9vfqfurted7do7uj.streamlit.app/)

---

## 15. Project Directory Structure

The following is a high-level overview of the project structure.

```text
customer-churn-mlops/
│
├── .github/
│   └── workflows/
│       ├── main.yml
│       └── scheduled_drift_retrain.yml
│
├── data/
│   ├── raw/
│   ├── ingested/
│   ├── processed/
│   └── monitoring/
│
├── models/
│   ├── model.pkl
│   ├── preprocessor.pkl
│   ├── metadata.json
│   └── model_artifacts/
│
├── reports/
│   ├── metrics.json
│   ├── model_comparison.csv
│   ├── evaluation_details.json
│   └── drift_report.json
│
├── src/
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_building.py
│   ├── model_evaluation.py
│   └── monitor_drift.py
│
├── tests/
│
├── app.py
├── params.yaml
├── dvc.yaml
├── dvc.lock
├── requirements.txt
├── requirements-dvc.txt
└── README.md
```

---

## 16. Installation and Execution

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/Niharika3532/customer-churn-mlops.git
```

### Step 2: Navigate to the Project

```bash
cd customer-churn-mlops
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Linux or WSL:

```bash
source .venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
pip install -r requirements-dvc.txt
```

### Step 6: Run the DVC Pipeline

```bash
dvc repro
```

### Step 7: Run Automated Tests

```bash
pytest -v
```

### Step 8: Start the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your browser.

---

## 17. MLOps Concepts Demonstrated

This project demonstrates the following MLOps concepts:

| Concept               | Tool / Technology         | Purpose                                     |
| --------------------- | ------------------------- | ------------------------------------------- |
| Programming           | Python                    | Project implementation                      |
| Data Processing       | Pandas, NumPy             | Data preparation                            |
| Machine Learning      | Scikit-learn              | Model training and evaluation               |
| Hyperparameter Tuning | Optuna                    | Search for suitable model parameters        |
| Experiment Tracking   | MLflow                    | Track and compare experiments               |
| Pipeline Versioning   | DVC                       | Manage and reproduce pipeline stages        |
| Model Serialization   | Joblib                    | Save and load model artifacts               |
| Web Application       | Streamlit                 | Interactive prediction dashboard            |
| Drift Detection       | KS Test, Chi-Square Test  | Identify data distribution changes          |
| Automated Testing     | Pytest                    | Verify project functionality                |
| CI/CD                 | GitHub Actions            | Automate validation and deployment workflow |
| Deployment            | Streamlit Community Cloud | Host the application                        |

---

## 18. Future Improvements

Potential improvements include:

- Integrating real production data into the monitoring pipeline.
- Monitoring prediction quality using actual customer outcomes.
- Adding more advanced model monitoring.
- Improving model validation using independent datasets.
- Adding model registry and model version promotion workflows.
- Improving automated retraining and deployment controls.

---

## 19. Key Learnings

Through this project, I gained practical experience in:

- Building an end-to-end machine learning pipeline.
- Training and comparing multiple machine learning algorithms.
- Performing hyperparameter tuning with Optuna.
- Tracking experiments using MLflow.
- Managing pipeline stages using DVC.
- Evaluating and selecting a champion model.
- Saving and reusing model artifacts.
- Developing an interactive Streamlit application.
- Detecting data drift using statistical methods.
- Automating testing and workflows using GitHub Actions.
- Deploying a machine learning application.

This project helped me understand how machine learning models can be developed, managed, deployed, and monitored as part of an MLOps workflow.

---

## 20. Author

**Niharika**

GitHub: (https://github.com/Niharika3532)

Project Repository: (https://github.com/Niharika3532/customer-churn-mlops)
