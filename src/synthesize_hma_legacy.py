
import argparse
import json
import time
from pathlib import Path
from datetime import datetime

import sdv
import pandas as pd

from sdv.metadata import MultiTableMetadata
from sdv.multi_table import HMASynthesizer

from create_hma_metadata import load_data, prepare_hma_data
from prepare_data import PRIMARY_KEYS, RELATIONSHIPS


ROOT = Path(__file__).resolve().parents[1]

TABLES = [
    "customers",
    "orders",
    "products",
    "order_items",
    "order_payments",
]


def save_data(data, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)

    for table, df in data.items():
        path = output_dir / f"{table}.parquet"
        df.to_parquet(path, index=False)

        print(f"Saved {table}: {len(df)} rows")


def restore_original_schema(synthetic_data, reference_data):
    restored_data = {}

    for table in TABLES:
        original_columns = reference_data[table].columns.tolist()

        restored_data[table] = synthetic_data[table][
            original_columns
        ].copy()

    return restored_data


def validate_synthetic_data(data):
    report = {}

    for table, df in data.items():
        keys = PRIMARY_KEYS[table]

        duplicate_keys = int(
            df.duplicated(subset=keys).sum()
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
        invalid_keys = int(
            (
                ~data[child][column].isin(
                    data[parent][column]
                )
            ).sum()
        )

        report[child][f"invalid_{column}"] = invalid_keys

    return report


def main():
    parser = argparse.ArgumentParser(
        description="Relational synthetic data generation using SDV HMA 1.17.0"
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

    args = parser.parse_args()

    if args.orders < 1:
        raise ValueError("Orders must be greater than zero.")

    if args.scale <= 0:
        raise ValueError("Scale must be greater than zero.")

    if sdv.__version__ != "1.17.0":
        raise RuntimeError(
            f"Expected SDV 1.17.0, found {sdv.__version__}. "
            "Please activate .venv_hma_legacy."
        )

    dataset_name = (
        f"orders_{args.orders}_seed_{args.seed}"
    )

    input_dir = (
        ROOT
        / "data"
        / "prepared"
        / dataset_name
    )

    metadata_path = (
    ROOT
    / "config"
    / "hma_legacy"
    / f"metadata_{args.orders}_seed_{args.seed}.json"
    )

    run_id = str(time.time_ns())

    output_dir = (
        ROOT
        / "results"
        / "hma_legacy"
        / dataset_name
        / run_id
    )

    if not input_dir.exists():
        raise FileNotFoundError(
            f"Training data not found: {input_dir}"
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata not found: {metadata_path}"
        )

    output_dir.mkdir(parents=True, exist_ok=False)

    timings = {}
    total_start = time.perf_counter()

    report = {
        "method": "HMA",
        "sdv_version": sdv.__version__,
        "pandas_version": pd.__version__,
        "run_id": run_id,
        "started_at": datetime.now().isoformat(),
        "requested_orders": args.orders,
        "subset_seed": args.seed,
        "scale": args.scale,
        "status": "running",
        "timings_seconds": timings,
    }

    report_path = output_dir / "report.json"

    print("=" * 60)
    print("SDV HMA Legacy - Synthetic Data Generation")
    print("=" * 60)

    print(f"SDV version: {sdv.__version__}")
    print(f"Dataset: {dataset_name}")
    print(f"Scale: {args.scale}")
    print(f"Output: {output_dir}")

    stage = "data_preparation"

    try:
        # -------------------------------------------------
        # 1. Load and prepare training data
        # -------------------------------------------------

        print("\nLoading training data...")

        start = time.perf_counter()

        reference_data = load_data(input_dir)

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
            print(f"  {table}: {len(df)} rows")

        # -------------------------------------------------
        # 2. Load and validate metadata
        # -------------------------------------------------

        stage = "metadata_validation"

        print("\nLoading metadata...")

        start = time.perf_counter()

        metadata = MultiTableMetadata.load_from_json(
            filepath=str(metadata_path)
        )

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

        synthesizer = HMASynthesizer(
            metadata=metadata,
            verbose=True,
        )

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
        # 9. Save restored synthetic data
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
        # 10. Complete report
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

        print(f"\nExecution failed during: {stage}")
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

        print(f"\nReport saved to: {report_path}")

    print("\n" + "=" * 60)
    print("HMA SYNTHESIS REPORT")
    print("=" * 60)

    print(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        )
    )

    print("\nHMA synthesis completed successfully.")


if __name__ == "__main__":
    main()
