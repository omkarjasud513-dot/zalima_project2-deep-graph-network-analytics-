
import pandas as pd
import numpy as np
import argparse
from pathlib import Path


def engineer_features(input_file, output_file):

    print("Loading PaySim dataset...")
    df = pd.read_csv(input_file)

    required = {
        "step", "type", "amount",
        "nameOrig", "nameDest",
        "oldbalanceOrg", "newbalanceOrig",
        "oldbalanceDest", "newbalanceDest"
    }

    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")

    # Preserve original row order.
    df["_row_order"] = range(len(df))

    # Sort transactions chronologically.
    df = df.sort_values("step", kind="stable").copy()

    print("Creating transaction features...")

    # Transaction amount and balance features.
    df["origin_balance_error"] = (
        df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    )

    df["destination_balance_error"] = (
        df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    )

    df["amount_to_origin_balance"] = (
        df["amount"] / df["oldbalanceOrg"].replace(0, np.nan)
    ).fillna(0)

    # Previous transaction counts for each account.
    df["origin_previous_transactions"] = (
        df.groupby("nameOrig").cumcount()
    )

    df["destination_previous_transactions"] = (
        df.groupby("nameDest").cumcount()
    )

    # Previous total amount sent by each origin account.
    df["origin_previous_amount"] = (
        df.groupby("nameOrig")["amount"].cumsum() - df["amount"]
    )

    # Encode transaction type.
    df = pd.get_dummies(
        df,
        columns=["type"],
        prefix="transaction_type",
        dtype=int
    )

    # Restore original row order.
    df = df.sort_values("_row_order").drop(columns=["_row_order"])

    Path(output_file).parent.mkdir(
        parents=True, exist_ok=True
    )

    df.to_csv(output_file, index=False)

    print("\nFeature engineering completed!")
    print("Total rows:", len(df))
    print("Total features:", len(df.columns))
    print("Saved results to:", output_file)

    return df


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/raw/paysim.csv"
    )

    parser.add_argument(
        "--output",
        default="reports/metrics/engineered_features.csv"
    )

    args = parser.parse_args()

    engineer_features(args.input, args.output)
