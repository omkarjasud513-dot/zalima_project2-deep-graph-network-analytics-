
import pandas as pd
import numpy as np
import argparse
import joblib

from pathlib import Path
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)


def train_fraud_model(input_file, model_file, metrics_file):

    print("Loading PaySim dataset...")
    df = pd.read_csv(input_file)

    target = "isFraud"

    if target not in df.columns:
        raise ValueError("Missing isFraud target column")

    # Remove identifiers and target from feature columns.
    drop_columns = [
        "nameOrig", "nameDest", "isFlaggedFraud"
    ]

    X = df.drop(columns=drop_columns + [target], errors="ignore")
    y = df[target].astype(int)

    # One-hot encode transaction type if it is still present.
    X = pd.get_dummies(X, columns=["type"], dtype=int)

    # Keep numeric features only.
    X = X.select_dtypes(include=[np.number])
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    print("Splitting training and testing data...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    fraud_count = int(y_train.sum())
    normal_count = len(y_train) - fraud_count

    if fraud_count == 0:
        raise ValueError("Training data contains no fraud examples")

    scale_weight = normal_count / fraud_count

    print("Training XGBoost model...")

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    print("Evaluating model...")

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    print("\nClassification Report:")
    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )
    print(report)

    print("\nConfusion Matrix:")
    matrix = confusion_matrix(y_test, predictions)
    print(matrix)

    metrics = {
        "roc_auc": roc_auc_score(y_test, probabilities),
        "average_precision": average_precision_score(
            y_test, probabilities
        ),
        "fraud_recall": (
            matrix[1, 1] / matrix[1].sum()
            if matrix[1].sum() else 0
        ),
        "fraud_precision": (
            matrix[1, 1] / matrix[:, 1].sum()
            if matrix[:, 1].sum() else 0
        )
    }

    Path(model_file).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_file).parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {"model": model, "feature_columns": list(X.columns)},
        model_file
    )

    pd.DataFrame([metrics]).to_csv(metrics_file, index=False)

    print("\nModel training completed!")
    print("Model saved to:", model_file)
    print("Metrics saved to:", metrics_file)
    print(metrics)

    return model, metrics


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/raw/paysim.csv"
    )

    parser.add_argument(
        "--model",
        default="models/xgboost_fraud_model.joblib"
    )

    parser.add_argument(
        "--metrics",
        default="reports/metrics/xgboost_metrics.csv"
    )

    args = parser.parse_args()

    train_fraud_model(
        args.input,
        args.model,
        args.metrics
    )
