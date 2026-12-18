
import pandas as pd
import argparse
import joblib

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)


def evaluate_model(input_file, model_file, output_dir):

    print("Loading dataset...")
    df = pd.read_csv(input_file)

    target = "isFraud"

    X = df.drop(
        columns=["nameOrig", "nameDest", "isFlaggedFraud", target],
        errors="ignore"
    )

    X = pd.get_dummies(X, columns=["type"], dtype=int)
    X = X.select_dtypes(include="number")
    X = X.replace([float("inf"), float("-inf")], 0).fillna(0)

    print("Loading trained model...")
    saved = joblib.load(model_file)

    model = saved["model"]
    feature_columns = saved["feature_columns"]

    X = X.reindex(columns=feature_columns, fill_value=0)

    y = df[target].astype(int)

    print("Generating predictions...")
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    print("\nClassification Report:")
    report = classification_report(
        y, predictions, zero_division=0
    )
    print(report)

    print("\nConfusion Matrix:")
    matrix = confusion_matrix(y, predictions)
    print(matrix)

    metrics = {
        "roc_auc": roc_auc_score(y, probabilities),
        "average_precision": average_precision_score(
            y, probabilities
        )
    }

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    pd.DataFrame([metrics]).to_csv(
        Path(output_dir) / "evaluation_metrics.csv",
        index=False
    )

    pd.DataFrame(matrix).to_csv(
        Path(output_dir) / "confusion_matrix.csv",
        index=False
    )

    with open(Path(output_dir) / "classification_report.txt", "w") as f:
        f.write(report)

    print("\nEvaluation reports saved to:", output_dir)


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", default="reports/evaluation")

    args = parser.parse_args()

    evaluate_model(
        args.input,
        args.model,
        args.output
    )
