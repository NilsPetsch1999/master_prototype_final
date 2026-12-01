
import argparse
import random
import numpy as np
import json
import time
from pathlib import Path
from datetime import datetime

import sdv
import pandas as pd

from sdv.metadata import MultiTableMetadata
from sdv.multi_table import HMASynthesizer

from create_hma_metadata_int import (
    load_data,
    prepare_hma_data,
    INTEGER_IDENTIFIER_COLUMNS,
)

from prepare_data import PRIMARY_KEYS, RELATIONSHIPS


ROOT = Path(__file__).resolve().parents[1]

UINT32_MAX = 4294967295


TABLES = [
    "customers",
    "orders",
    "products",
    "order_items",
    "order_payments",
]


def save_data(data, output_dir):

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for table, df in data.items():

        path = output_dir / f"{table}.parquet"

        df.to_parquet(
            path,
            index=False,
        )

        print(f"Saved {table}: {len(df):,} rows")


def restore_original_schema(
    synthetic_data,
    reference_data,
):

    restored_data = {}

    for table in TABLES:

        original_columns = (
            reference_data[table].columns.tolist()
        )

        missing_columns = [
            column
            for column in original_columns
            if column not in synthetic_data[table].columns
        ]

        if missing_columns:

            raise ValueError(
                f"Missing columns in {table}: "
                f"{missing_columns}"
            )

        restored_data[table] = synthetic_data[table][
            original_columns
        ].copy()

    return restored_data


def validate_synthetic_data(data):

    report = {}

    for table, df in data.items():

        keys = PRIMARY_KEYS[table]

        duplicate_keys = int(
            df.duplicated(
                subset=keys
            ).sum()
        )

        null_keys = int(
            df[keys].isna().any(axis=1).sum()
        )

        report[table] = {
            "rows": len(df),
            "duplicate_keys": duplicate_keys,
            "null_keys": null_keys,
        }

    for child, column, parent in RELATIONSHIPS:

        valid_keys = (
            data[child][column].notna()
            & data[child][column].isin(
                data[parent][column]
            )
        )

        invalid_keys = int(
            (~valid_keys).sum()
        )

        report[child][
            f"invalid_{column}"
        ] = invalid_keys

    return report


def validate_integer_identifiers(
    data,
    include_surrogate_keys=False,
):

    report = {}

    surrogate_keys = {
        "synthetic_item_id",
        "synthetic_payment_id",
    }

    for table, columns in INTEGER_IDENTIFIER_COLUMNS.items():

        for column in columns:

            if (
                column in surrogate_keys
                and not include_surrogate_keys
            ):

                continue

            if column not in data[table].columns:

                raise ValueError(
                    f"Missing identifier: "
                    f"{table}.{column}"
                )

            series = data[table][column]

            numeric = pd.to_numeric(
                series,
                errors="coerce",
            )

            non_numeric = int(
                (
                    series.notna()
                    & numeric.isna()
                ).sum()
            )

            non_integer = int(
                (
                    numeric.notna()
                    & (numeric % 1 != 0)
                ).sum()
            )

            outside_unsigned_range = int(
                (
                    (numeric < 0)
                    | (numeric > UINT32_MAX)
                ).sum()
            )

            zero_identifiers = int(
                (numeric == 0).sum()
            )

            null_values = int(
                series.isna().sum()
            )

            native_integer_dtype = bool(
                pd.api.types.is_integer_dtype(
                    series.dtype
                )
            )

            integer_compatible = (
                non_numeric == 0
                and non_integer == 0
                and outside_unsigned_range == 0
                and null_values == 0
            )

            report[f"{table}.{column}"] = {
                "dtype": str(series.dtype),
                "rows": len(series),
                "distinct_values": int(
                    series.nunique()
                ),
                "native_integer_dtype": (
                    native_integer_dtype
                ),
                "non_numeric_values": non_numeric,
                "non_integer_values": non_integer,
                "outside_unsigned_range": (
                    outside_unsigned_range
                ),
                "zero_identifiers": zero_identifiers,
                "null_values": null_values,
                "integer_compatible": (
                    integer_compatible
                ),
            }

            if (
                integer_compatible
                and len(series) > 0
            ):

                report[f"{table}.{column}"].update({
                    "minimum": int(numeric.min()),
                    "maximum": int(numeric.max()),
                })

    return report


def compare_row_counts(
    reference_data,
    synthetic_data,
):

    report = {}

    for table in TABLES:

        reference_rows = len(
            reference_data[table]
        )

        generated_rows = len(
            synthetic_data[table]
        )

        difference = (
            generated_rows - reference_rows
        )

        relative_difference = (
            difference / reference_rows * 100
            if reference_rows > 0
            else None
        )

        report[table] = {
            "reference_rows": reference_rows,
            "generated_rows": generated_rows,
            "difference": difference,
            "relative_difference_percent": (
                relative_difference
            ),
            "row_counts_match": (
                reference_rows == generated_rows
            ),
        }

    return report


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Relational synthetic data generation "
            "using SDV HMA 1.17.0 "
            "with integer identifiers"
        )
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
        "--scale",
        type=float,
        default=1.0,
    )

    parser.add_argument("--variant", choices=["baseline", "categorical", "monetary", "combined", "leaf_gamma"], required=True)
    parser.add_argument("--generation-seed", type=int, default=42)
    args = parser.parse_args()

    if args.orders < 1:

        raise ValueError(
            "Orders must be greater than zero."
        )

    if args.scale <= 0:

        raise ValueError(
            "Scale must be greater than zero."
        )

    if sdv.__version__ != "1.17.0":

        raise RuntimeError(
            f"Expected SDV 1.17.0, "
            f"found {sdv.__version__}. "
            "Please activate .venv_hma_legacy."
        )

    dataset_name = (
        f"orders_{args.orders}_seed_{args.seed}"
    )

    input_dir = (
        ROOT
        / "data"
        / "prepared_int"
        / dataset_name
    )

    metadata_path = (
        ROOT
        / "config"
        / "hma_int"
        / f"metadata_{args.orders}_seed_{args.seed}.json"
    )

    run_id = f"{args.variant}_{time.time_ns()}"

    output_dir = (
        ROOT
        / "results"
        / "hma_int"
        / dataset_name
        / run_id
    )

    if not input_dir.exists():

        raise FileNotFoundError(
            f"Training data not found: "
            f"{input_dir}"
        )

    if not metadata_path.exists():

        raise FileNotFoundError(
            f"Metadata not found: "
            f"{metadata_path}"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    timings = {}

    total_start = time.perf_counter()

    report = {
        "method": "HMA",
        "variant": args.variant,
        "generation_seed_requested": args.generation_seed,
        "identifier_type": "int",
        "sdv_version": sdv.__version__,
        "pandas_version": pd.__version__,
        "run_id": run_id,
        "started_at": datetime.now().isoformat(),
        "requested_orders": args.orders,
        "subset_seed": args.seed,
        "scale": args.scale,
        "input_directory": str(input_dir),
        "metadata_path": str(metadata_path),
        "output_directory": str(output_dir),
        "external_postprocessing_applied": False,
        "status": "running",
        "timings_seconds": timings,
    }

    report_path = output_dir / "report.json"

    print("=" * 60)
    print("SDV HMA - INTEGER SYNTHETIC DATA GENERATION")
    print("=" * 60)

    print(f"SDV version: {sdv.__version__}")
    print(f"Dataset: {dataset_name}")
    print("Identifier type: int")
    print(f"Scale: {args.scale}")
    print(f"Input: {input_dir}")
    print(f"Metadata: {metadata_path}")
    print(f"Output: {output_dir}")

    stage = "data_preparation"

    try:

        # -------------------------------------------------
        # 1. Load and prepare training data
        # -------------------------------------------------

        print("\nLoading training data...")

        start = time.perf_counter()

        reference_data = load_data(
            input_dir
        )

        training_data = prepare_hma_data(
            reference_data
        )

        timings["data_preparation"] = (
            time.perf_counter() - start
        )

        report["training_rows"] = {
            table: len(df)
            for table, df in training_data.items()
        }

        print("\nTraining data:")

        for table, df in training_data.items():

            print(
                f"  {table}: "
                f"{len(df):,} rows"
            )

        # -------------------------------------------------
        # 2. Load and validate metadata
        # -------------------------------------------------

        stage = "metadata_validation"

        print("\nLoading metadata...")

        start = time.perf_counter()

        metadata = MultiTableMetadata.load_from_json(
            filepath=str(metadata_path)
        )

        changed = {
            "order_items": ["order_item_id"],
            "order_payments": ["payment_sequential", "payment_installments"],
            "products": ["product_photos_qty"],
        }
        if args.variant in {"categorical", "combined"}:
            for table, columns in changed.items():
                for column in columns:
                    metadata.update_column(table_name=table, column_name=column, sdtype="categorical")
        report["categorical_changes"] = changed if args.variant in {"categorical", "combined"} else {}
        metadata.save_to_json(filepath=str(output_dir / "metadata.json"))
        metadata.validate()

        metadata.validate_data(
            data=training_data
        )

        timings["metadata_validation"] = (
            time.perf_counter() - start
        )

        print("Metadata validation successful.")

        # -------------------------------------------------
        # 3. Initialize HMA synthesizer
        # -------------------------------------------------

        stage = "initialization"

        print("\nInitializing HMA synthesizer...")

        start = time.perf_counter()

        random.seed(args.generation_seed)
        np.random.seed(args.generation_seed)
        synthesizer = HMASynthesizer(
            metadata=metadata,
            verbose=True,
        )

        monetary_distributions = {
            "order_items": {"price": "gamma", "freight_value": "gamma"},
            "order_payments": {"payment_value": "gamma"},
        }
        report["monetary_distributions"] = (
            monetary_distributions if args.variant in {"monetary", "combined"} else {}
        )
        if args.variant in {"monetary", "combined"}:
            for table, distributions in monetary_distributions.items():
                synthesizer.set_table_parameters(
                    table_name=table,
                    table_parameters={"numerical_distributions": distributions},
                )
                actual = synthesizer.get_table_parameters(table)["synthesizer_parameters"]
                if actual["numerical_distributions"] != distributions:
                    raise RuntimeError(f"Distribution configuration mismatch: {table}")

        if args.variant == "leaf_gamma":
            for table in ("order_items", "order_payments"):
                synthesizer.set_table_parameters(
                    table_name=table,
                    table_parameters={"default_distribution": "gamma"},
                )
                actual = synthesizer.get_table_parameters(table)["synthesizer_parameters"]
                if actual["default_distribution"] != "gamma" or actual["numerical_distributions"]:
                    raise RuntimeError(f"Distribution configuration mismatch: {table}")
            report["table_default_distribution_changes"] = {
                "order_items": "gamma", "order_payments": "gamma"
            }

        report["table_parameters"] = {
            table: synthesizer.get_table_parameters(table) for table in TABLES
        }
        # Keep the report serializable even if a parameter is a custom object.
        report["table_parameters"] = json.loads(json.dumps(report["table_parameters"], default=str))
        timings["initialization"] = (
            time.perf_counter() - start
        )

        print("HMA initialization successful.")

        # -------------------------------------------------
        # 4. Train HMA model
        # -------------------------------------------------

        stage = "training"

        print("\nStarting HMA training...")

        start = time.perf_counter()

        synthesizer.fit(
            data=training_data
        )

        timings["training"] = (
            time.perf_counter() - start
        )

        print(
            "\nTraining completed in "
            f"{timings['training']:.2f} seconds."
        )

        # -------------------------------------------------
        # 5. Generate synthetic data
        # -------------------------------------------------

        stage = "generation"

        print("\nGenerating synthetic data...")

        start = time.perf_counter()

        synthetic_data = synthesizer.sample(
            scale=args.scale
        )

        timings["generation"] = (
            time.perf_counter() - start
        )

        print(
            "Generation completed in "
            f"{timings['generation']:.2f} seconds."
        )

        report["generated_rows"] = {
            table: len(df)
            for table, df in synthetic_data.items()
        }

        # -------------------------------------------------
        # 6. Save raw synthetic data
        # -------------------------------------------------

        stage = "raw_save"

        print("\nSaving raw synthetic data...")

        start = time.perf_counter()

        save_data(
            synthetic_data,
            output_dir / "raw",
        )

        timings["raw_save"] = (
            time.perf_counter() - start
        )

        # -------------------------------------------------
        # 7. Restore original relational schema
        # -------------------------------------------------

        stage = "schema_restoration"

        print("\nRestoring original schema...")

        start = time.perf_counter()

        restored_data = restore_original_schema(
            synthetic_data,
            reference_data,
        )

        if args.variant in {"categorical", "combined"}:
            for table, columns in changed.items():
                for column in columns:
                    series = restored_data[table][column]
                    numeric = pd.to_numeric(series, errors="raise")
                    if not numeric.isna().equals(series.isna()):
                        raise ValueError(f"NULL mask changed: {table}.{column}")
                    if (numeric.dropna() % 1 != 0).any():
                        raise ValueError(f"Noninteger category: {table}.{column}")
                    restored_data[table][column] = numeric.astype("Int64")
        timings["schema_restoration"] = (
            time.perf_counter() - start
        )

        # -------------------------------------------------
        # 8. Validate primary and foreign keys
        # -------------------------------------------------

        stage = "validation"

        print("\nValidating synthetic data...")

        start = time.perf_counter()

        validation = validate_synthetic_data(
            restored_data
        )

        timings["validation"] = (
            time.perf_counter() - start
        )

        report["validation"] = validation

        report["integrity_valid"] = all(
            value == 0
            for table_report in validation.values()
            for key, value in table_report.items()
            if key != "rows"
        )

        # -------------------------------------------------
        # 9. Validate integer identifiers
        # -------------------------------------------------

        stage = "identifier_validation"

        print("\nValidating integer identifiers...")

        start = time.perf_counter()

        report["identifier_validation"] = (
            validate_integer_identifiers(
                restored_data
            )
        )

        report["integer_identifiers_compatible"] = all(
            column_report["integer_compatible"]
            for column_report
            in report["identifier_validation"].values()
        )

        report["all_identifiers_native_integer"] = all(
            column_report["native_integer_dtype"]
            for column_report
            in report["identifier_validation"].values()
        )

        report["raw_identifier_validation"] = (
            validate_integer_identifiers(
                synthetic_data,
                include_surrogate_keys=True,
            )
        )

        timings["identifier_validation"] = (
            time.perf_counter() - start
        )

        # -------------------------------------------------
        # 10. Compare row counts
        # -------------------------------------------------

        stage = "row_count_validation"

        print("\nComparing row counts...")

        start = time.perf_counter()

        report["row_count_comparison"] = (
            compare_row_counts(
                reference_data,
                restored_data,
            )
        )

        report["row_counts_match"] = all(
            table_report["row_counts_match"]
            for table_report
            in report["row_count_comparison"].values()
        )

        timings["row_count_validation"] = (
            time.perf_counter() - start
        )

        # -------------------------------------------------
        # 11. Save restored synthetic data
        # -------------------------------------------------

        stage = "restored_save"

        print("\nSaving restored synthetic data...")

        start = time.perf_counter()

        save_data(
            restored_data,
            output_dir / "restored",
        )

        timings["restored_save"] = (
            time.perf_counter() - start
        )

        # -------------------------------------------------
        # 12. Complete report
        # -------------------------------------------------

        report["total_training_rows"] = sum(
            report["training_rows"].values()
        )

        report["total_generated_rows"] = sum(
            report["generated_rows"].values()
        )

        report["status"] = "completed"

    except (Exception, KeyboardInterrupt) as error:

        report["status"] = "failed"
        report["failed_stage"] = stage
        report["error_type"] = type(error).__name__
        report["error_message"] = str(error)

        print(
            f"\nExecution failed during: {stage}"
        )

        print(f"Error: {error}")

        raise

    finally:

        timings["total"] = (
            time.perf_counter() - total_start
        )

        report["finished_at"] = (
            datetime.now().isoformat()
        )

        report_path.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print(
            f"\nReport saved to: {report_path}"
        )

    print("\n" + "=" * 60)
    print("HMA INTEGER SYNTHESIS REPORT")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    print(
        f"Training rows: "
        f"{report['total_training_rows']:,}"
    )

    print(
        f"Generated rows: "
        f"{report['total_generated_rows']:,}"
    )

    print(
        f"Training duration: "
        f"{timings['training']:.2f} seconds"
    )

    print(
        f"Generation duration: "
        f"{timings['generation']:.2f} seconds"
    )

    print(
        f"Total duration: "
        f"{timings['total']:.2f} seconds"
    )

    print(
        f"Row counts match: "
        f"{report['row_counts_match']}"
    )

    print(
        f"Relational integrity valid: "
        f"{report['integrity_valid']}"
    )

    print(
        f"Integer identifiers compatible: "
        f"{report['integer_identifiers_compatible']}"
    )

    print(
        f"All identifiers native integer: "
        f"{report['all_identifiers_native_integer']}"
    )

    print(
        "\nHMA integer synthesis completed successfully."
    )


if __name__ == "__main__":
    main()
