
import pandas as pd
import argparse
from pathlib import Path


def analyze_network_flow(input_file, output_file):

    print("Loading PaySim dataset...")
    df = pd.read_csv(input_file)

    required = {"nameOrig", "nameDest", "amount"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")

    df = df.dropna(subset=["nameOrig", "nameDest", "amount"])
    df = df[df["amount"] > 0]

    print("Calculating outgoing transactions...")

    outgoing = df.groupby("nameOrig").agg(
        total_sent=("amount", "sum"),
        outgoing_transactions=("amount", "count"),
        unique_receivers=("nameDest", "nunique")
    )

    print("Calculating incoming transactions...")

    incoming = df.groupby("nameDest").agg(
        total_received=("amount", "sum"),
        incoming_transactions=("amount", "count"),
        unique_senders=("nameOrig", "nunique")
    )

    print("Combining network flow metrics...")

    results = outgoing.join(incoming, how="outer").fillna(0)

    results["net_flow"] = (
        results["total_received"] - results["total_sent"]
    )

    results.index.name = "account"
    results = results.reset_index()

    results = results.sort_values(
        "total_sent",
        ascending=False
    )

    Path(output_file).parent.mkdir(
        parents=True, exist_ok=True
    )

    results.to_csv(output_file, index=False)

    print("\nTop 10 accounts by total money sent:")
    print(results.head(10).to_string(index=False))

    print("\nNetwork flow analysis completed!")
    print("Saved results to:", output_file)

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="data/raw/paysim.csv"
    )

    parser.add_argument(
        "--output",
        default="reports/metrics/network_flow.csv"
    )

    args = parser.parse_args()

    analyze_network_flow(args.input, args.output)
