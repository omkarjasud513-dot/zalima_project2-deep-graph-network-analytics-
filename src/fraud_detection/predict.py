
import pandas as pd
import numpy as np
import argparse
import joblib

from pathlib import Path


def predict_fraud(input_file, model_file, output_file):

    print("Loading transaction data...")
    df = pd.read_csv(input_file)

    print("Loading trained XGBoost model...")
    saved = joblib.load(model_file)

    model = saved["model"]
    feature_columns = saved["feature_columns"]

    # Prepare features in the same format as training.
    X = df.drop(
        columns=["nameOrig", "nameDest", "isFlaggedFraud", "isFraud"],
        errors="ignore"
    )

    X = pd.get_dummies(X, columns=["type"], dtype=int)

    X = X.select_dtypes(include=[np.number])
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0)

    X = X.reindex(
        columns=feature_columns,
        fill_value=0
    )

    print("Predicting fraud probabilities...")

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    results = df.copy()

    results["fraud_probability"] = probabilities
    results["fraud_prediction"] = predictions

    results["fraud_status"] = results[
        "fraud_prediction"
    ].map({
        0: "Legitimate",
        1: "Fraud"
    })

    Path(output_file).parent.mkdir(
        parents=True, exist_ok=True
    )

    results.to_csv(output_file, index=False)

    print("\nPrediction Summary:")
    print(results["fraud_status"].value_counts())

    print("\nPrediction completed!")
    print("Saved predictions to:", output_file)

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)

    parser.add_argument(
        "--model",
        default="models/xgboost_fraud_test.joblib"
    )

    parser.add_argument(
        "--output",
        default="reports/predictions/fraud_predictions.csv"
    )

    args = parser.parse_args()

    predict_fraud(
        args.input,
        args.model,
        args.output
    )
