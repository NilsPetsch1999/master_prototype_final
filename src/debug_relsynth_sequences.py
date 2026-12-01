
import argparse
import json

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]


def frequency(series):
    counts = series.value_counts().sort_index()

    return {
        str(key): int(value)
        for key, value in counts.items()
    }


def analyze_sequences(data, orders, table, sequence_column):

    df = data[table].copy()

    keys = ["order_id", sequence_column]

    duplicate_excess = int(
        df.duplicated(subset=keys).sum()
    )

    duplicate_rows = int(
        df.duplicated(subset=keys, keep=False).sum()
    )

    null_keys = int(
        df[keys].isna().any(axis=1).sum()
    )

    groups = df.groupby("order_id")

    group_sizes = groups.size()

    noncontiguous_orders = 0
    examples = []

    for order_id, group in groups:

        actual = sorted(
            group[sequence_column].dropna().tolist()
        )

        expected = list(
            range(1, len(group) + 1)
        )

        if actual != expected:

            noncontiguous_orders += 1

            if len(examples) < 10:
                examples.append({
                    "order_id": str(order_id),
                    "actual": actual,
                    "expected": expected,
                })

    orders_with_records = set(
        df["order_id"].dropna()
    )

    all_orders = set(
        orders["order_id"].dropna()
    )

    orders_without_records = len(
        all_orders - orders_with_records
    )

    invalid_order_ids = len(
        orders_with_records - all_orders
    )

    return {
        "table": table,
        "sequence_column": sequence_column,
        "rows": len(df),
        "total_orders": len(all_orders),
        "distinct_orders": len(orders_with_records),
        "orders_without_records": orders_without_records,
        "invalid_distinct_order_ids": invalid_order_ids,
        "duplicate_excess": duplicate_excess,
        "rows_involved_in_duplicates": duplicate_rows,
        "null_keys": null_keys,
        "noncontiguous_orders": noncontiguous_orders,
        "noncontiguous_orders_percent": (
            noncontiguous_orders / len(group_sizes) * 100
            if len(group_sizes) else None
        ),
        "sequence_distribution": frequency(
            df[sequence_column]
        ),
        "group_size_distribution": frequency(
            group_sizes
        ),
        "noncontiguous_examples": examples,
    }


def load_data(directory):

    tables = [
        "orders",
        "order_items",
        "order_payments",
    ]

    return {
        table: pd.read_parquet(
            directory / f"{table}.parquet"
        )
        for table in tables
    }


def analyze_dataset(data):

    return {
        "order_items": analyze_sequences(
            data,
            data["orders"],
            "order_items",
            "order_item_id",
        ),
        "order_payments": analyze_sequences(
            data,
            data["orders"],
            "order_payments",
            "payment_sequential",
        ),
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--orders",
        type=int,
        default=1000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--run-id",
        required=True,
    )

    args = parser.parse_args()

    dataset_name = (
        f"orders_{args.orders}_seed_{args.seed}"
    )

    reference_dir = (
        ROOT
        / "data"
        / "prepared"
        / dataset_name
    )

    run_dir = (
        ROOT
        / "results"
        / "relsynth"
        / dataset_name
        / args.run_id
    )

    synthetic_dir = run_dir / "raw"

    reference = load_data(reference_dir)

    synthetic = load_data(synthetic_dir)

    report = {
        "method": "relsynth",
        "run_id": args.run_id,
        "reference": analyze_dataset(reference),
        "synthetic": analyze_dataset(synthetic),
    }

    output_path = (
        run_dir / "sequence_analysis.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    print("=" * 60)
    print("RELSYNTH SEQUENCE ANALYSIS")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
            default=str,
        )
    )

    print(f"\nReport saved: {output_path}")


if __name__ == "__main__":
    main()
