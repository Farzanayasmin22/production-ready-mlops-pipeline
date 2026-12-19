# Customer Churn Prediction – End-to-End MLOps Pipeline

An end-to-end Machine Learning Operations (MLOps) project that predicts customer churn using Machine Learning and implements a reproducible, trackable, containerized and monitorable ML lifecycle.

This project shows how a traditional Machine Learning model can be turned into a structured MLOps workflow: data preprocessing, model training, experiment tracking, data versioning, API development, containerization, continuous integration and drift monitoring.

<!-- After you add screenshots to an images/ folder, uncomment these lines:

## Demo

![FastAPI docs](images/fastapi_docs.png)
![MLflow experiment](images/mlflow_experiment.png)
![Data drift report](images/drift_report.png)
-->

---

## 1. Project Overview

### Problem Statement

Customer churn occurs when customers discontinue their service or switch to another provider. It is a major challenge for subscription-based businesses, particularly telecommunications companies.

Identifying customers who are likely to leave helps businesses:

- Take proactive retention measures.
- Improve customer satisfaction.
- Reduce customer acquisition costs.
- Develop targeted marketing strategies.
- Increase customer lifetime value and revenue.

### Objective

Develop a Machine Learning model that predicts whether a customer is likely to churn based on demographic information, account details and subscribed services, and manage its lifecycle with an MLOps workflow from data preprocessing to model serving and monitoring.

---

## 2. Architecture

```mermaid
flowchart TD
    A[Raw Customer Data] --> B[Data Preprocessing]
    B --> C[Processed Dataset]

    C --> D[Model Training]
    D --> E[Model Evaluation]
    E --> F[MLflow Experiment Tracking]

    C --> G[DVC Data Versioning]
    G --> H[Google Drive DVC Remote]

    E --> I[Trained Model Artifact]
    I --> J[FastAPI Model Serving]
    J --> K[Docker Container]

    K --> L[Container Hosting - Render Planned]
    L --> M[Model Monitoring]
    M --> N[Data Drift Detection]

    O[GitHub Repository] --> P[GitHub Actions CI]
```

### Workflow

1. **Data Collection:** Load the Telco Customer Churn dataset.
2. **Data Preprocessing:** Clean the data and prepare numerical and categorical features.
3. **Data Versioning:** Use DVC to version datasets and pipeline stages.
4. **Model Training:** Train a Logistic Regression model using a Scikit-learn pipeline.
5. **Model Evaluation:** Evaluate the model with classification metrics (done inside `train.py`).
6. **Experiment Tracking:** Log parameters, metrics and the model with MLflow.
7. **Model Serving:** Serve predictions through a FastAPI application.
8. **Containerization:** Package the API and its dependencies with Docker.
9. **Continuous Integration:** Run automated checks with GitHub Actions.
10. **Monitoring:** Analyze data drift with Evidently AI.

---

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas, NumPy | Data manipulation and numerical operations |
| Scikit-learn | Preprocessing and model training pipeline |
| MLflow | Experiment tracking (parameters, metrics, model artifacts) |
| DVC | Dataset and pipeline versioning, without storing large files in Git |
| Google Drive | Remote storage for DVC-managed data and artifacts only (it does not host the API) |
| FastAPI | Serving predictions through HTTP endpoints |
| Docker | Packaging the API into a portable container |
| Git & GitHub | Source code management |
| GitHub Actions | Continuous Integration |
| Evidently AI | Data drift detection |
| Render | Planned hosting for the containerized API (not deployed yet) |

---

## 4. Dataset Information

**Dataset:** [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (Kaggle)

- Total records: 7,043
- Original columns: 21
- Identifier removed: `customerID`
- Target variable: `Churn` (Yes / No)

The dataset covers customer demographics, contract type, internet services, payment methods, monthly charges, total charges and tenure.

### Data Preprocessing

- Remove the `customerID` identifier.
- Convert `TotalCharges` to numeric. The few blank values belong to customers with a tenure of 0 (not yet billed), so they are filled with 0.
- Encode categorical variables with `OneHotEncoder`.
- Scale numerical features with `StandardScaler`.
- Separate input features from the target label.

Encoding and scaling are part of a Scikit-learn pipeline, so training and inference apply exactly the same transformations.

---

## 5. Machine Learning Model

### Logistic Regression

Logistic Regression is the classification algorithm. The Scikit-learn pipeline contains:

- `StandardScaler` for numerical features
- `OneHotEncoder` for categorical features
- `LogisticRegression` for classification

### Evaluation

The model is evaluated in `src/train.py` using accuracy, precision, recall, F1-score and a confusion matrix, on a stratified 80/20 train/test split.

| Metric | Score |
|---|---:|
| Accuracy | 80.55% |
| Churn Precision | 0.66 |
| Churn Recall | 0.56 |
| Churn F1-score | 0.60 |

**Confusion Matrix**

| | Predicted No | Predicted Yes |
|---|---:|---:|
| Actual No | 926 | 109 |
| Actual Yes | 165 | 209 |

### Model Interpretation

The model reaches about 80.55% accuracy, but churn recall is only 56%: it finds just over half of the customers who actually leave. For churn, missing a real churner is usually more costly than a false alarm, so accuracy alone is not enough. Improving recall is the main next step for the model.

---

## 6. MLOps Implementation

### A. Data and Pipeline Versioning – DVC

- Tracks the raw and processed datasets.
- Defines pipeline stages (`preprocess`, `train`) in `dvc.yaml`.
- Records exact versions in `dvc.lock` for reproducibility.
- Uses Google Drive as the DVC remote (storage only).

### B. Experiment Tracking – MLflow

Experiment name: `Customer-Churn-Prediction`

Each training run logs its parameters, evaluation metrics and the trained model, so runs can be compared in the MLflow UI.

### C. Model Serving – FastAPI

The API loads the saved Scikit-learn pipeline and returns a churn prediction for an incoming customer record. Interactive documentation is available at `/docs`.

### D. Containerization – Docker

The API, trained model and dependencies are packaged into one container, so the application runs the same way on any machine.

### E. Continuous Integration – GitHub Actions

A workflow in `.github/workflows/ci.yml` runs automatically when code is pushed to GitHub.

### F. Model Monitoring – Evidently AI

`monitoring.py` compares reference data with a "current" batch and generates an HTML data drift report.

The current batch is **simulated**: a sample of the data in which `MonthlyCharges` is shifted by +30 to imitate real-world drift. Evidently flagged exactly that column (1 of 19 columns drifted). Dataset-level drift was not triggered, because the default threshold requires 50% of columns to drift.

The generated report (`data_drift_report.html`) is not committed to the repository. Run `python monitoring.py` to create it locally.

---

## 7. Project Structure

```text
production-ready-mlops-pipeline/
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── api/
│   └── main.py
│
├── src/
│   ├── data_inspection.py
│   ├── data_preprocessing.py
│   └── train.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── Dockerfile
├── monitoring.py
│
├── dvc.yaml
├── dvc.lock
├── .dvcignore
├── .gitignore
│
├── requirements.txt
├── requirements-api.txt
│
└── README.md
```

Datasets, trained models, local MLflow runs, DVC caches, credentials and virtual environments are excluded from GitHub. Data and model artifacts are managed through DVC.

---

## 8. Installation and Setup

### Prerequisites

- Python 3.10+
- Git
- Docker (optional, for the container)

### Steps

1. **Clone the repository**

   ```bash
   git clone https://github.com/Farzanayasmin22/production-ready-mlops-pipeline.git
   cd production-ready-mlops-pipeline
   ```

2. **Create and activate a virtual environment** (Windows PowerShell)

   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Get the dataset.** Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) and place it in `data/raw/`.

   > `dvc pull` only works with the author's private Google Drive remote, so other users should download the dataset manually.

5. **Run the pipeline** (preprocessing, then training with MLflow tracking)

   ```bash
   dvc repro
   ```

6. **View the experiments**

   ```bash
   mlflow ui
   ```

7. **Run the API**

   ```bash
   uvicorn api.main:app --host 0.0.0.0 --port 8000
   ```

   Open the interactive documentation at `http://127.0.0.1:8000/docs`.

8. **Generate the drift report** (optional)

   ```bash
   python monitoring.py
   ```

---

## 9. Docker

Run step 5 above first, so the trained model exists in `models/`.

```bash
docker build -t customer-churn-img:v1 .
docker run -d -p 8000:8000 --name customer-churn-container customer-churn-img:v1
docker ps
```

API documentation: `http://localhost:8000/docs`

---

## 10. DVC Commands

```bash
dvc repro    # re-run the pipeline stages that changed
dvc push     # upload versioned data to the remote (needs access)
dvc pull     # download versioned data from the remote (needs access)
```

---

## 11. Deployment Status

The API is containerized with Docker and runs locally. Render is the planned hosting platform, but a public cloud deployment has **not** been completed yet.

---

## 12. Future Improvements

- Add unit and integration tests (starting with preprocessing and the API).
- Improve churn recall, for example with class weights or a lower decision threshold, and compare runs in MLflow.
- Experiment with more advanced classification algorithms.
- Validate API inputs more strictly and add authentication.
- Deploy the container to the cloud, with automated deployment and rollback.
- Log production predictions and trigger retraining when drift is detected.

---

## 13. Key Learnings

- Building an end-to-end Machine Learning pipeline with Scikit-learn.
- Versioning data and pipeline stages with DVC.
- Tracking experiments with MLflow.
- Serving a model with FastAPI.
- Containerizing an application with Docker.
- Automating checks with GitHub Actions.
- Detecting data drift with Evidently, and why accuracy alone can be misleading for churn.

---

## Author

**Farsana Yasmin**

Data Science and MLOps learner

GitHub: [@Farzanayasmin22](https://github.com/Farzanayasmin22)

*This project was built as part of my practical learning journey in Data Science, Machine Learning and MLOps.*