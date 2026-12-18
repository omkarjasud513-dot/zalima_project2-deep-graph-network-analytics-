
import pandas as pd
import networkx as nx
import argparse
from pathlib import Path


def detect_cycles(input_file, output_file, max_cycle_length=4):

    print("Loading transaction dataset...")
    df = pd.read_csv(input_file)

    required = {"nameOrig", "nameDest", "amount"}
    if not required.issubset(df.columns):
        raise ValueError(f"Missing columns: {required - set(df.columns)}")

    df = df.dropna(subset=["nameOrig", "nameDest", "amount"])
    df = df[df["amount"] > 0]

    print("Building transaction graph...")
    G = nx.DiGraph()

    for row in df.itertuples(index=False):
        G.add_edge(row.nameOrig, row.nameDest)

    print("Detecting suspicious cycles...")
    cycles = []

    for cycle in nx.simple_cycles(G, length_bound=max_cycle_length):
        if len(cycle) >= 2:
            cycles.append({
                "cycle_length": len(cycle),
                "accounts": " -> ".join(cycle + [cycle[0]])
            })

    results = pd.DataFrame(
        cycles,
        columns=["cycle_length", "accounts"]
    )

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_file, index=False)

    print(f"Cycles detected: {len(results)}")
    print("Saved results to:", output_file)

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", default="data/raw/paysim.csv")
    parser.add_argument(
        "--output",
        default="reports/metrics/cycle_detection.csv"
    )
    parser.add_argument("--max-cycle-length", type=int, default=4)

    args = parser.parse_args()

    detect_cycles(
        args.input,
        args.output,
        args.max_cycle_length
    )
