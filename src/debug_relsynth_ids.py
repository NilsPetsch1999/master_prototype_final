
import argparse
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

ID_COLUMNS = {
    "customers": [
        "customer_id",
        "customer_unique_id",
    ],
    "orders": [
        "order_id",
        "customer_id",
    ],
    "products": [
        "product_id",
    ],
    "order_items": [
        "order_id",
        "product_id",
        "seller_id",
    ],
    "order_payments": [
        "order_id",
    ],
}

MAX_LENGTH = 32


def analyze_ids(reference, synthetic):

    ref = reference.dropna().astype(str)
    syn = synthetic.dropna().astype(str)

    lengths = syn.str.len()

    ref_values = set(ref)
    syn_values = set(syn)

    overlapping_values = ref_values & syn_values

    too_long = syn[lengths > MAX_LENGTH]

    invalid_format = syn[
        ~syn.str.fullmatch(r"[0-9a-f]{32}")
    ]

    return {
        "reference_rows": len(reference),
        "synthetic_rows": len(synthetic),

        "reference_distinct_ids": len(ref_values),
        "synthetic_distinct_ids": len(syn_values),

        "null_values": int(
            synthetic.isna().sum()
        ),

        "minimum_length": (
            int(lengths.min())
            if len(lengths) else None
        ),

        "maximum_length": (
            int(lengths.max())
            if len(lengths) else None
        ),

        "length_distribution": {
            str(key): int(value)
            for key, value in
            lengths.value_counts().sort_index().items()
        },

        "values_exceeding_mysql_length": len(
            too_long
        ),

        "values_exceeding_mysql_length_percent": (
            len(too_long) / len(syn) * 100
            if len(syn) else None
        ),

        "values_not_matching_reference_format": len(
            invalid_format
        ),

        "overlapping_distinct_ids": len(
            overlapping_values
        ),

        "overlapping_distinct_ids_percent": (
            len(overlapping_values)
            / len(syn_values) * 100
            if syn_values else None
        ),

        "overlapping_rows": int(
            syn.isin(ref_values).sum()
        ),

        "too_long_examples": (
            too_long.drop_duplicates()
            .head(5).tolist()
        ),

        "format_violation_examples": (
            invalid_format.drop_duplicates()
            .head(5).tolist()
        ),

        "overlap_examples": (
            sorted(overlapping_values)[:5]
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

    report = {
        "method": "relsynth",
        "run_id": args.run_id,
        "mysql_max_identifier_length": MAX_LENGTH,
        "columns": {},
    }

    total_length_violations = 0

    for table, columns in ID_COLUMNS.items():

        reference = pd.read_parquet(
            reference_dir / f"{table}.parquet"
        )

        synthetic = pd.read_parquet(
            synthetic_dir / f"{table}.parquet"
        )

        for column in columns:

            result = analyze_ids(
                reference[column],
                synthetic[column],
            )

            report["columns"][
                f"{table}.{column}"
            ] = result

            total_length_violations += (
                result[
                    "values_exceeding_mysql_length"
                ]
            )

    report["total_length_violations"] = (
        total_length_violations
    )

    report["identifier_length_compatible"] = (
        total_length_violations == 0
    )

    output_path = (
        run_dir / "identifier_analysis.json"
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
        )

    print("=" * 60)
    print("RELSYNTH IDENTIFIER ANALYSIS")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(f"\nReport saved: {output_path}")


if __name__ == "__main__":
    main()
