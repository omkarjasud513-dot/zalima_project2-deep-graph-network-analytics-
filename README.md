# Deep Graph Network Analytics for Syndicated Fraud Detection

## Project Overview

This project implements a graph-based fraud detection system using the PaySim Mobile Money Transactions dataset.

The system analyzes financial transaction networks to identify suspicious accounts and fraudulent transaction patterns using graph analytics, machine learning, and XGBoost classification.

The primary objective is to detect syndicated fraud by combining network-based risk scoring with transaction-level machine learning.

## Key Features

- **PageRank Risk Scoring:** Identifies high-risk accounts using graph centrality.
- **Cycle Detection:** Detects suspicious transaction cycles.
- **Network Flow Analysis:** Analyzes money movement patterns between accounts.
- **Feature Engineering:** Generates meaningful fraud detection features.
- **XGBoost Classification:** Predicts fraudulent transactions.
- **Model Evaluation:** Evaluates classification performance.
- **Fraud Prediction:** Generates fraud probabilities and prediction labels.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| Pandas | Data processing |
| NumPy | Numerical computation |
| NetworkX | Graph analytics |
| XGBoost | Fraud classification |
| Scikit-learn | Model evaluation |
| Joblib | Model serialization |
| Git & GitHub | Version control |

## Project Architecture

```text
zalima_project2/
│
├── data/
│   └── raw/
│       └── paysim.csv
│
├── models/
│   └── xgboost_fraud_test.joblib
│
├── reports/
│   ├── evaluation/
│   │   ├── classification_report.txt
│   │   ├── confusion_matrix.csv
│   │   └── evaluation_metrics.csv
│   │
│   ├── metrics/
│   │   ├── pagerank_risk_test.csv
│   │   ├── cycle_detection_test.csv
│   │   ├── network_flow_test.csv
│   │   ├── engineered_features_test.csv
│   │   └── xgboost_metrics_test.csv
│   │
│   └── predictions/
│       └── fraud_predictions.csv
│
├── src/
│   └── fraud_detection/
│       ├── pagerank_risk.py
│       ├── cycle_detection.py
│       ├── network_flow.py
│       ├── feature_engineering.py
│       ├── xgboost_model.py
│       ├── evaluation.py
│       └── predict.py
│
├── download_dataset.py
├── .gitignore
└── README.md
```

## Dataset

**PaySim Mobile Money Transactions Dataset**

The dataset simulates mobile money transactions and contains transaction details such as:

- Transaction type
- Transaction amount
- Sender account
- Receiver account
- Transaction balance
- Fraud labels

Dataset source: [PaySim Dataset on Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1)

The dataset is not included in this GitHub repository because of its large file size.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/omkarjasud513-dot/zalima_project2-deep-graph-network-analytics-.git
```

### 2. Navigate to the project

```bash
cd zalima_project2-deep-graph-network-analytics-
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install pandas numpy networkx scikit-learn xgboost joblib matplotlib
```

### 6. Download the PaySim dataset

Obtain the dataset from Kaggle and place `paysim.csv` inside:

```text
data/raw/
```

## Running Predictions

After installing dependencies and placing the trained model in the models directory, run:

```bash
python src/fraud_detection/predict.py --input paysim_predict_sample.csv
```

The prediction output is saved to:

```text
reports/predictions/fraud_predictions.csv
```

## Sample Prediction Results

The prediction module was tested on a sample of 10,000 transactions.

| Prediction | Transactions |
|---|---:|
| Legitimate | 9,912 |
| Fraud | 88 |
| Total | 10,000 |

These are model predictions, not independently verified fraud cases.

## Evaluation

The project generates:

- Classification report
- Confusion matrix
- Evaluation metrics
- PageRank risk scores
- Cycle detection results
- Network flow analysis
- Engineered features
- Fraud prediction results

## Project Objective

To develop an intelligent fraud detection framework that combines graph analytics and machine learning to identify suspicious financial transaction networks and improve fraud investigation.

## Future Enhancements

- Deploy the model using FastAPI.
- Build a Streamlit fraud monitoring dashboard.
- Implement Docker containerization.
- Create an automated CI/CD pipeline using Jenkins or GitHub Actions.
- Deploy the application on AWS.
- Integrate MLOps model monitoring and retraining.

## Author

**Omkar Shivaji Jasud**

GitHub: [omkarjasud513-dot](https://github.com/omkarjasud513-dot)

LinkedIn: [Omkar Jasud](https://www.linkedin.com/in/omkar-jasud-651163379)

---

*Academic and portfolio project focused on Graph Analytics, Machine Learning, and Financial Fraud Detection.*