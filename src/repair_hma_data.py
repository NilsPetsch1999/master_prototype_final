
import argparse
import json
import time
from pathlib import Path
from datetime import datetime

import pandas as pd

from prepare_data import PRIMARY_KEYS, RELATIONSHIPS


ROOT = Path(__file__).resolve().parents[1]

TABLES = [
    "customers",
    "orders",
    "products",
    "order_items",
    "order_payments",
]

SEQUENCE_COLUMNS = {
    "order_items": "order_item_id",
    "order_payments": "payment_sequential",
}


def load_data(input_dir):
    data = {}

    for table in TABLES:
        path = input_dir / f"{table}.parquet"

        if not path.exists():
            raise FileNotFoundError(path)

        data[table] = pd.read_parquet(path)

        print(f"Loaded {table}: {len(data[table])} rows")

    return data


def validate_data(data):
    report = {}

    for table, df in data.items():
        keys = PRIMARY_KEYS[table]

        report[table] = {
            "rows": len(df),
            "duplicate_keys": int(
                df.duplicated(subset=keys).sum()
            ),
            "null_keys": int(
                df[keys].isna().any(axis=1).sum()
            ),
        }

    for child, column, parent in RELATIONSHIPS:
        invalid = int(
            (
                data[child][column].isna()
                | ~data[child][column].isin(
                    data[parent][column]
                )
            ).sum()
        )

        report[child][f"invalid_{column}"] = invalid

    return report


def integrity_valid(report):
    return all(
        value == 0
        for table_report in report.values()
        for key, value in table_report.items()
        if key != "rows"
    )


def validate_repair_preconditions(data, report):
    # Do not repair ambiguous parent identifiers.
    for table in ["customers", "orders", "products"]:
        if report[table]["duplicate_keys"] > 0:
            raise ValueError(
                f"Duplicate parent keys in {table}."
            )

    # Do not silently repair missing primary keys
    # or invalid foreign key relationships.
    for table, table_report in report.items():
        if table_report["null_keys"] > 0:
            raise ValueError(
                f"Missing primary keys in {table}."
            )

        for key, value in table_report.items():
            if key.startswith("invalid_") and value > 0:
                raise ValueError(
                    f"Invalid relationship: {table}.{key}"
                )


def count_non_contiguous_sequences(
    df,
    sequence_column,
):
    invalid = 0

    for _, group in df.groupby("order_id"):
        actual = sorted(
            group[sequence_column].tolist()
        )

        expected = list(
            range(1, len(group) + 1)
        )

        if actual != expected:
            invalid += 1

    return invalid


def repair_sequences(df, sequence_column):
    repaired = df.copy().reset_index(drop=True)

    original_values = repaired[
        sequence_column
    ].copy()

    # Preserve the original relative sequence order.
    # Use the original row position to resolve ties.
    ordered = repaired.sort_values(
        by=["order_id", sequence_column],
        kind="stable",
    )

    new_sequences = (
        ordered.groupby(
            "order_id",
            sort=False,
        ).cumcount() + 1
    )

    # Align the new values with the original rows.
    repaired[sequence_column] = (
        new_sequences
        .reindex(repaired.index)
        .astype("int64")
    )

    changed_values = int(
        (
            original_values
            != repaired[sequence_column]
        ).sum()
    )

    report = {
        "sequence_column": sequence_column,
        "rows": len(repaired),
        "distinct_orders": int(
            repaired["order_id"].nunique()
        ),
        "changed_values": changed_values,
        "changed_values_percentage": (
            changed_values / len(repaired) * 100
            if len(repaired) > 0
            else 0.0
        ),
        "non_contiguous_orders_before": (
            count_non_contiguous_sequences(
                df,
                sequence_column,
            )
        ),
        "non_contiguous_orders_after": (
            count_non_contiguous_sequences(
                repaired,
                sequence_column,
            )
        ),
    }

    return repaired, report


def verify_unchanged_attributes(
    original_data,
    repaired_data,
):
    for table in TABLES:
        original = original_data[table]
        repaired = repaired_data[table]

        if len(original) != len(repaired):
            raise ValueError(
                f"Row count changed in {table}."
            )

        excluded = SEQUENCE_COLUMNS.get(table)

        columns = [
            column
            for column in original.columns
            if column != excluded
        ]

        pd.testing.assert_frame_equal(
            original[columns].reset_index(drop=True),
            repaired[columns].reset_index(drop=True),
        )

    print(
        "All non-sequence attributes remain unchanged."
    )


def save_data(data, output_dir):
    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    for table, df in data.items():
        path = output_dir / f"{table}.parquet"

        df.to_parquet(
            path,
            index=False,
        )

        print(f"Saved {table}: {len(df)} rows")


def main():
    parser = argparse.ArgumentParser(
        description="Deterministic HMA sequence repair"
    )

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

    parser.add_argument(
        "--result-folder",
        choices=["hma_legacy", "hma_int"],
        default="hma_legacy",
    )

    args = parser.parse_args()

    run_dir = (
        ROOT
        / "results"
        / args.result_folder
        / f"orders_{args.orders}_seed_{args.seed}"
        / args.run_id
    )

    input_dir = run_dir / "restored"
    output_dir = run_dir / "repaired"

    report_path = run_dir / "repair_report.json"

    if not input_dir.exists():
        raise FileNotFoundError(input_dir)

    if output_dir.exists() or report_path.exists():
        raise FileExistsError(
            "Repair output already exists. "
            "Existing results will not be overwritten."
        )

    total_start = time.perf_counter()
    timings = {}

    print("=" * 60)
    print("HMA DATA REPAIR")
    print("=" * 60)

    # -------------------------------------------------
    # 1. Load original synthetic data
    # -------------------------------------------------

    start = time.perf_counter()

    original_data = load_data(input_dir)

    timings["data_loading"] = (
        time.perf_counter() - start
    )

    # -------------------------------------------------
    # 2. Validate before repair
    # -------------------------------------------------

    start = time.perf_counter()

    validation_before = validate_data(
        original_data
    )

    validate_repair_preconditions(
        original_data,
        validation_before,
    )

    timings["validation_before"] = (
        time.perf_counter() - start
    )

    # -------------------------------------------------
    # 3. Repair sequence columns
    # -------------------------------------------------

    start = time.perf_counter()

    repaired_data = {
        table: df.copy()
        for table, df in original_data.items()
    }

    repair_details = {}

    for table, sequence_column in (
        SEQUENCE_COLUMNS.items()
    ):
        print(
            f"\nRepairing {table}.{sequence_column}..."
        )

        repaired, details = repair_sequences(
            repaired_data[table],
            sequence_column,
        )

        repaired_data[table] = repaired
        repair_details[table] = details

        print(
            "Changed sequence values:",
            details["changed_values"],
        )

    timings["sequence_repair"] = (
        time.perf_counter() - start
    )

    # -------------------------------------------------
    # 4. Validate after repair
    # -------------------------------------------------

    start = time.perf_counter()

    validation_after = validate_data(
        repaired_data
    )

    verify_unchanged_attributes(
        original_data,
        repaired_data,
    )

    valid = integrity_valid(
        validation_after
    )

    timings["validation_after"] = (
        time.perf_counter() - start
    )

    if not valid:
        raise ValueError(
            "Relational integrity is still invalid."
        )

    # -------------------------------------------------
    # 5. Save repaired data
    # -------------------------------------------------

    start = time.perf_counter()

    save_data(
        repaired_data,
        output_dir,
    )

    timings["data_saving"] = (
        time.perf_counter() - start
    )

    timings["total"] = (
        time.perf_counter() - total_start
    )

    # -------------------------------------------------
    # 6. Generate repair report
    # -------------------------------------------------

    report = {
        "method": "HMA",
        "result_folder": args.result_folder,
        "run_id": args.run_id,
        "requested_orders": args.orders,
        "subset_seed": args.seed,
        "repair_method": (
            "deterministic_sequence_renumbering"
        ),
        "completed_at": datetime.now().isoformat(),
        "status": "completed",
        "timings_seconds": timings,
        "repair_details": repair_details,
        "validation_before": validation_before,
        "validation_after": validation_after,
        "integrity_valid_before": integrity_valid(
            validation_before
        ),
        "integrity_valid_after": valid,
        "non_sequence_attributes_unchanged": True,
        "total_changed_values": sum(
            details["changed_values"]
            for details in repair_details.values()
        ),
        "total_rows": sum(
            len(df)
            for df in repaired_data.values()
        ),
    }

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("HMA REPAIR REPORT")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
    )

    print(f"\nReport saved to: {report_path}")
    print("HMA data repair completed successfully.")


if __name__ == "__main__":
    main()
