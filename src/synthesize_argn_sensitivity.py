
import argparse
import json
import time
import traceback
from datetime import datetime
from pathlib import Path
from importlib.metadata import version

import pandas as pd
import torch

from mostlyai.sdk import MostlyAI


ROOT = Path(__file__).resolve().parents[1]

TABLES = [
    "customers",
    "orders",
    "products",
    "order_items",
    "order_payments",
]

PRIMARY_KEYS = {
    "customers": ["customer_id"],
    "orders": ["order_id"],
    "products": ["product_id"],
    "order_items": ["order_id", "order_item_id"],
    "order_payments": ["order_id", "payment_sequential"],
}

RELATIONSHIPS = [
    ("orders", "customer_id", "customers", "customer_id"),
    ("order_items", "order_id", "orders", "order_id"),
    ("order_items", "product_id", "products", "product_id"),
    ("order_payments", "order_id", "orders", "order_id"),
]

IDENTIFIER_COLUMNS = {
    "customers": ["customer_id", "customer_unique_id"],
    "orders": ["order_id", "customer_id"],
    "products": ["product_id"],
    "order_items": ["order_id", "product_id", "seller_id"],
    "order_payments": ["order_id"],
}

SURROGATE_KEYS = {
    "order_items": "synthetic_item_id",
    "order_payments": "synthetic_payment_id",
}


def save_json(path, content):
    path.write_text(
        json.dumps(
            content,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def status_value(status):
    return str(getattr(status, "value", status)).upper()


def load_reference(input_dir):
    return {
        table: pd.read_parquet(
            input_dir / f"{table}.parquet"
        )
        for table in TABLES
    }


def save_tables(data, output_dir):
    output_dir.mkdir(parents=True, exist_ok=False)

    for table, df in data.items():
        df.to_parquet(
            output_dir / f"{table}.parquet",
            index=False,
        )


def restore_schema(raw, reference):
    restored = {}

    for table in TABLES:
        df = raw[table].copy()

        if table in SURROGATE_KEYS:
            surrogate = SURROGATE_KEYS[table]

            if surrogate not in df.columns:
                raise ValueError(
                    f"Missing surrogate key: {table}.{surrogate}"
                )

            df = df.drop(columns=[surrogate])

        expected = list(reference[table].columns)

        missing = set(expected) - set(df.columns)
        additional = set(df.columns) - set(expected)

        if missing or additional:
            raise ValueError(
                f"Schema mismatch in {table}: "
                f"missing={missing}, additional={additional}"
            )

        restored[table] = df[expected].copy()

    return restored


def validate_integrity(data):
    report = {
        "primary_keys": {},
        "foreign_keys": {},
        "integrity_valid": True,
    }

    for table, keys in PRIMARY_KEYS.items():
        df = data[table]

        duplicate_keys = int(
            df.duplicated(subset=keys).sum()
        )

        null_keys = int(
            df[keys].isna().any(axis=1).sum()
        )

        valid = duplicate_keys == 0 and null_keys == 0

        report["primary_keys"][table] = {
            "columns": keys,
            "rows": len(df),
            "duplicate_keys": duplicate_keys,
            "null_keys": null_keys,
            "valid": valid,
        }

        if not valid:
            report["integrity_valid"] = False

    for child, fk, parent, pk in RELATIONSHIPS:
        child_values = data[child][fk]
        parent_values = data[parent][pk]

        # Native representation: no conversion or repair.
        invalid_mask = (
            child_values.isna()
            | ~child_values.isin(parent_values.dropna())
        )

        invalid_count = int(invalid_mask.sum())
        total = len(child_values)

        relationship = f"{child}.{fk}->{parent}.{pk}"

        report["foreign_keys"][relationship] = {
            "total_foreign_keys": total,
            "invalid_foreign_keys": invalid_count,
            "valid_foreign_keys": total - invalid_count,
            "valid_rate": (
                (total - invalid_count) / total
                if total else None
            ),
            "valid": invalid_count == 0,
        }

        if invalid_count:
            report["integrity_valid"] = False

    return report


def validate_identifiers(data, reference):
    report = {
        "columns": {},
        "integer_identifiers_compatible": True,
        "all_identifiers_native_integer": True,
    }

    for table, columns in IDENTIFIER_COLUMNS.items():
        for column in columns:
            values = data[table][column]

            numeric = pd.to_numeric(
                values,
                errors="coerce",
            )

            null_count = int(values.isna().sum())

            non_numeric = int(
                (values.notna() & numeric.isna()).sum()
            )

            non_integer = int(
                (
                    numeric.notna()
                    & ((numeric % 1) != 0)
                ).sum()
            )

            outside_range = int(
                (
                    (numeric < 0)
                    | (numeric > 4294967295)
                ).sum()
            )

            zero_count = int((numeric == 0).sum())

            native_integer = bool(
                pd.api.types.is_integer_dtype(values.dtype)
            )

            compatible = (
                null_count == 0
                and non_numeric == 0
                and non_integer == 0
                and outside_range == 0
            )

            reference_values = pd.to_numeric(
                reference[table][column],
                errors="raise",
            )

            overlap = numeric.notna() & numeric.isin(
                reference_values
            )

            valid_numeric = numeric.dropna()

            report["columns"][f"{table}.{column}"] = {
                "rows": len(values),
                "dtype": str(values.dtype),
                "native_integer": native_integer,
                "distinct_values": int(values.nunique()),
                "reference_distinct_values": int(
                    reference_values.nunique()
                ),
                "null_values": null_count,
                "non_numeric_values": non_numeric,
                "non_integer_values": non_integer,
                "outside_unsigned_range": outside_range,
                "zero_values": zero_count,
                "minimum": (
                    valid_numeric.min()
                    if len(valid_numeric) else None
                ),
                "maximum": (
                    valid_numeric.max()
                    if len(valid_numeric) else None
                ),
                "reference_overlap_rows": int(
                    overlap.sum()
                ),
                "reference_overlap_distinct": int(
                    numeric[overlap].nunique()
                ),
                "integer_compatible": compatible,
            }

            if not compatible:
                report[
                    "integer_identifiers_compatible"
                ] = False

            if not native_integer:
                report[
                    "all_identifiers_native_integer"
                ] = False

    return report


def compare_row_counts(reference, synthetic):
    result = {}

    for table in TABLES:
        ref_count = len(reference[table])
        syn_count = len(synthetic[table])

        result[table] = {
            "reference_rows": ref_count,
            "synthetic_rows": syn_count,
            "difference": syn_count - ref_count,
            "relative_difference_percent": (
                (syn_count - ref_count) / ref_count * 100
                if ref_count else None
            ),
        }

    return result


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--orders", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument(
        "--training-seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--generation-seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--generator-id",
        type=str,
        default=None,
    )

    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--reuse-trained", action="store_true")
    args = parser.parse_args()
    if not 0.0 < args.temperature <= 2.0:
        parser.error("Temperature must be greater than 0 and at most 2")
    if args.reuse_trained and not args.generator_id:
        parser.error("--reuse-trained requires --generator-id")
    if args.reuse_trained and (args.orders, args.seed, args.training_seed, args.generator_id) != (1000, 42, 42, "3ac5a63e-76d2-48f7-8fbf-b11693899a75"):
        parser.error("Reuse is restricted to the documented 1000-order pilot generator")

    dataset_name = f"orders_{args.orders}_seed_{args.seed}"

    input_dir = (
        ROOT / "data" / "prepared_int" / dataset_name
    )

    config_dir = (
        ROOT / "config" / "argn_int" / dataset_name
    )

    run_id = f"temp_{args.temperature:.2f}_{time.time_ns()}"

    run_dir = (
        ROOT / "results" / "argn_int"
        / dataset_name / run_id
    )

    run_dir.mkdir(parents=True, exist_ok=False)

    started = time.perf_counter()

    report = {
        "run_id": run_id,
        "method": "TabularARGN",
        "sampling_temperature": args.temperature,
        "training_reused": args.reuse_trained,
        "dataset": dataset_name,
        "started_at": datetime.now().isoformat(),
        "subset_seed": args.seed,
        "training_seed": args.training_seed,
        "generation_seed": args.generation_seed,
        "versions": {
            package: version(package)
            for package in [
                "mostlyai",
                "mostlyai-engine",
                "torch",
                "pandas",
                "pyarrow",
            ]
        },
        "hardware": {
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "gpu": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else None
            ),
        },
        "timings_seconds": {},
        "external_postprocessing_applied": False,
        "status": "running",
    }

    timings = report["timings_seconds"]

    stage = "reference_loading"

    try:
        print("\n=== REFERENCE LOADING ===")

        t = time.perf_counter()

        reference = load_reference(input_dir)

        generator_config = load_json(
            config_dir / "generator_config.json"
        )

        generation_config = load_json(
            config_dir / "generation_config.json"
        )

        generator_config["random_state"] = (
            args.training_seed
        )

        generation_config["random_state"] = (
            args.generation_seed
        )

        for table in generation_config["tables"]:
            table["configuration"]["sampling_temperature"] = args.temperature

        report["reference_rows"] = {
            table: len(df)
            for table, df in reference.items()
        }

        timings[stage] = time.perf_counter() - t

        stage = "sdk_initialization"

        print("\n=== SDK INITIALIZATION ===")

        t = time.perf_counter()

        mostly = MostlyAI(local=True)

        timings[stage] = time.perf_counter() - t

        stage = "generator_initialization"

        print("\n=== GENERATOR INITIALIZATION ===")

        t = time.perf_counter()

        if args.generator_id:
            generator = mostly.generators.get(
                args.generator_id
            )

            report["existing_generator_used"] = True

            if generator.random_state != args.training_seed:
                raise ValueError(
                    "Existing generator training seed "
                    "does not match requested seed."
                )

        else:
            generator_config["name"] = (
                f"olist_argn_int_{args.orders}_{run_id}"
            )

            generator = mostly.train(
                config=generator_config,
                start=False,
                wait=False,
                progress_bar=False,
            )

            report["existing_generator_used"] = False

        report["generator_id"] = str(generator.id)

        effective_config = generator.config()

        save_json(
            run_dir / "generator_config.json",
            effective_config.model_dump(mode="json"),
        )

        report["model_configuration"] = {
            table.name: (
                table.tabular_model_configuration.model_dump(
                    mode="json"
                )
                if table.tabular_model_configuration
                else None
            )
            for table in effective_config.tables
        }

        current_status = status_value(
            generator.training_status
        )

        report["initial_training_status"] = current_status

        print("Generator ID:", generator.id)
        print("Training status:", current_status)

        timings[stage] = time.perf_counter() - t
        if args.reuse_trained:
            if current_status != "DONE":
                raise RuntimeError(f"Expected trained generator, got {current_status}")
            report["training_status"] = current_status
            report["sdk_training_time"] = generator.training_time
            timings["training"] = 0.0
            print("Reusing trained generator; no training performed.")
        else:
            if current_status != "NEW":
                raise RuntimeError(
                    "Generator must be untrained. "
                    f"Current status: {current_status}"
                )

            stage = "training"

            print("\n=== TRAINING ===")

            save_json(run_dir / "report.json", report)

            t = time.perf_counter()

            generator.training.start()

            generator.training.wait(
                progress_bar=True,
                interval=2,
            )

            timings[stage] = time.perf_counter() - t

            generator = mostly.generators.get(
                str(generator.id)
            )

            training_status = status_value(
                generator.training_status
            )

            report["training_status"] = training_status
            report["sdk_training_time"] = generator.training_time

            print("Training status:", training_status)
            print("Training seconds:", timings[stage])

            if training_status != "DONE":
                raise RuntimeError(
                    f"Training unsuccessful: {training_status}"
                )

        save_json(run_dir / "report.json", report)

        stage = "generation"

        print("\n=== GENERATION ===")

        generation_config["name"] = (
            f"olist_argn_int_{args.orders}_{run_id}"
        )

        save_json(
            run_dir / "generation_config.json",
            generation_config,
        )

        t = time.perf_counter()

        synthetic_dataset = mostly.generate(
            generator=generator,
            config=generation_config,
            start=True,
            wait=True,
            progress_bar=True,
        )

        timings[stage] = time.perf_counter() - t

        report["synthetic_dataset_id"] = str(
            synthetic_dataset.id
        )

        print("Generation seconds:", timings[stage])

        stage = "synthetic_loading"

        t = time.perf_counter()

        raw = synthetic_dataset.data(
            return_type="dict"
        )

        if set(raw) != set(TABLES):
            raise ValueError(
                f"Unexpected generated tables: {list(raw)}"
            )

        timings[stage] = time.perf_counter() - t

        stage = "raw_save"

        print("\n=== RAW DATA STORAGE ===")

        t = time.perf_counter()

        save_tables(raw, run_dir / "raw")

        timings[stage] = time.perf_counter() - t

        stage = "schema_restoration"

        t = time.perf_counter()

        restored = restore_schema(raw, reference)

        timings[stage] = time.perf_counter() - t

        stage = "integrity_validation"

        print("\n=== INTEGRITY VALIDATION ===")

        t = time.perf_counter()

        report["integrity"] = validate_integrity(
            restored
        )

        timings[stage] = time.perf_counter() - t

        stage = "identifier_validation"

        t = time.perf_counter()

        report["identifiers"] = validate_identifiers(
            restored,
            reference,
        )

        timings[stage] = time.perf_counter() - t

        stage = "row_count_validation"

        t = time.perf_counter()

        report["row_counts"] = compare_row_counts(
            reference,
            restored,
        )

        report["total_reference_rows"] = sum(
            len(df) for df in reference.values()
        )

        report["total_synthetic_rows"] = sum(
            len(df) for df in restored.values()
        )

        report["row_counts_match"] = all(
            item["difference"] == 0
            for item in report["row_counts"].values()
        )

        report["schema_valid"] = True

        timings[stage] = time.perf_counter() - t

        stage = "restored_save"

        t = time.perf_counter()

        save_tables(
            restored,
            run_dir / "restored",
        )

        timings[stage] = time.perf_counter() - t

        stage = "sdk_reports"

        t = time.perf_counter()

        report["sdk_report_errors"] = []

        try:
            generator.reports(
                file_path=run_dir / "model_reports.zip"
            )
        except Exception as exc:
            report["sdk_report_errors"].append(str(exc))

        try:
            synthetic_dataset.reports(
                file_path=run_dir / "data_reports.zip"
            )
        except Exception as exc:
            report["sdk_report_errors"].append(str(exc))

        try:
            generator.training.logs(
                file_path=run_dir / "training_logs.zip"
            )
        except Exception as exc:
            report["sdk_report_errors"].append(str(exc))

        timings[stage] = time.perf_counter() - t

        report["status"] = "completed"

    except Exception as exc:
        report["status"] = "failed"
        report["failed_stage"] = stage
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()

        raise

    finally:
        timings["total"] = time.perf_counter() - started

        report["finished_at"] = datetime.now().isoformat()

        save_json(run_dir / "report.json", report)

        print("\n=== FINAL REPORT ===")

        print(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )

        print("\nResults directory:", run_dir)


if __name__ == "__main__":
    main()
