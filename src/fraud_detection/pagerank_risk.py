
import pandas as pd
import networkx as nx
import argparse
from pathlib import Path


def calculate_pagerank_risk(input_file, output_file):

    print("Loading PaySim dataset...")

    df = pd.read_csv(input_file)

    required = {"nameOrig", "nameDest", "amount"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")

    df = df.dropna(subset=["nameOrig", "nameDest", "amount"])
    df = df[df["amount"] > 0]

    print("Building transaction graph...")

    # Aggregate repeated transactions between accounts.
    edges = (
        df.groupby(["nameOrig", "nameDest"])
        .size()
        .reset_index(name="transaction_count")
    )

    G = nx.from_pandas_edgelist(
        edges,
        source="nameOrig",
        target="nameDest",
        edge_attr="transaction_count",
        create_using=nx.DiGraph()
    )

    print("Calculating PageRank...")

    pagerank = nx.pagerank(
        G,
        alpha=0.85,
        weight="transaction_count"
    )

    results = pd.DataFrame(
        pagerank.items(),
        columns=["account", "pagerank"]
    )

    # Convert scores into relative percentile risk scores.
    results["risk_score"] = (
        results["pagerank"].rank(pct=True) * 100
    ).round(2)

    results = results.sort_values(
        "risk_score",
        ascending=False
    )

    Path(output_file).parent.mkdir(
        parents=True, exist_ok=True
    )

    results.to_csv(output_file, index=False)

    print("\nTop 10 accounts by PageRank risk score:")
    print(results.head(10).to_string(index=False))

    print("\nPageRank analysis completed!")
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
        default="reports/metrics/pagerank_risk.csv"
    )

    args = parser.parse_args()

    calculate_pagerank_risk(
        args.input,
        args.output
    )
