import argparse
import json
import subprocess
import sys
import time
import traceback

from datetime import datetime
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
RELSYNTH_EXE = Path(sys.executable).parent / "relsynth.exe"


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
    ("orders", "customer_id", "customers"),
    ("order_items", "order_id", "orders"),
    ("order_items", "product_id", "products"),
    ("order_payments", "order_id", "orders"),
]


def save_json(path, data):
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=2,
            ensure_ascii=False,
            default=str,
        )


def load_tables(directory):
    data = {}

    for table in TABLES:
        path = directory / f"{table}.parquet"

        if not path.exists():
            raise FileNotFoundError(path)

        data[table] = pd.read_parquet(path)

    return data


def validate_data(reference, synthetic):
    report = {
        "tables": {},
        "relationships": {},
    }

    integrity_valid = True
    row_counts_match = True
    schema_valid = True

    # -------------------------------------------------
    # Table structure and primary keys
    # -------------------------------------------------

    for table in TABLES:
        ref = reference[table]
        syn = synthetic[table]

        keys = PRIMARY_KEYS[table]

        missing_columns = sorted(
            set(ref.columns) - set(syn.columns)
        )

        additional_columns = sorted(
            set(syn.columns) - set(ref.columns)
        )

        missing_key_columns = [
            key for key in keys
            if key not in syn.columns
        ]

        if missing_key_columns:
            duplicate_keys = None
            null_keys = None
            integrity_valid = False

        else:
            duplicate_keys = int(
                syn.duplicated(subset=keys).sum()
            )

            null_keys = int(
                syn[keys].isna().any(axis=1).sum()
            )

            if duplicate_keys or null_keys:
                integrity_valid = False

        reference_rows = len(ref)
        synthetic_rows = len(syn)

        row_difference = (
            synthetic_rows - reference_rows
        )

        if row_difference != 0:
            row_counts_match = False

        if missing_columns or additional_columns:
            schema_valid = False

        report["tables"][table] = {
            "reference_rows": reference_rows,
            "synthetic_rows": synthetic_rows,
            "row_difference": row_difference,
            "row_difference_percent": (
                row_difference / reference_rows * 100
                if reference_rows else None
            ),
            "primary_key": keys,
            "duplicate_keys": duplicate_keys,
            "null_keys": null_keys,
            "missing_columns": missing_columns,
            "additional_columns": additional_columns,
            "missing_key_columns": missing_key_columns,
        }

    # -------------------------------------------------
    # Foreign keys
    # -------------------------------------------------

    for child, column, parent in RELATIONSHIPS:

        parent_key = PRIMARY_KEYS[parent][0]

        name = (
            f"{child}.{column}"
            f"->{parent}.{parent_key}"
        )

        if (
            column not in synthetic[child].columns
            or parent_key not in synthetic[parent].columns
        ):
            report["relationships"][name] = {
                "invalid_foreign_keys": None,
                "valid": False,
                "error": "Missing relationship column",
            }

            integrity_valid = False
            continue

        parent_values = set(
            synthetic[parent][parent_key]
            .dropna()
            .tolist()
        )

        child_values = synthetic[child][column]

        invalid_mask = (
            child_values.isna()
            | ~child_values.isin(parent_values)
        )

        invalid_count = int(invalid_mask.sum())

        total_count = len(child_values)

        valid_rate = (
            (total_count - invalid_count)
            / total_count * 100
            if total_count else None
        )

        report["relationships"][name] = {
            "total_foreign_keys": total_count,
            "invalid_foreign_keys": invalid_count,
            "valid_rate_percent": valid_rate,
            "valid": invalid_count == 0,
        }

        if invalid_count:
            integrity_valid = False

    # -------------------------------------------------
    # Overall results
    # -------------------------------------------------

    report["total_reference_rows"] = sum(
        len(reference[table])
        for table in TABLES
    )

    report["total_synthetic_rows"] = sum(
        len(synthetic[table])
        for table in TABLES
    )

    report["integrity_valid"] = integrity_valid
    report["schema_valid"] = schema_valid
    report["row_counts_match"] = row_counts_match

    return report


IDENTIFIER_COLUMNS = {
    "customers": ["customer_id", "customer_unique_id"],
    "orders": ["order_id", "customer_id"],
    "products": ["product_id"],
    "order_items": ["order_id", "product_id", "seller_id"],
    "order_payments": ["order_id"],
}


def validate_integer_identifiers(reference, synthetic):
    report = {}
    for table, columns in IDENTIFIER_COLUMNS.items():
        for column in columns:
            name = f"{table}.{column}"
            if column not in synthetic[table]:
                report[name] = {"integer_compatible": False,
                                "native_integer_dtype": False,
                                "error": "Missing identifier column"}
                continue
            series = synthetic[table][column]
            numeric = pd.to_numeric(series, errors="coerce")
            non_numeric = int((series.notna() & numeric.isna()).sum())
            non_integer = int((numeric.notna() & (numeric % 1 != 0)).sum())
            outside = int(((numeric < 0) | (numeric > 4294967295)).sum())
            nulls = int(series.isna().sum())
            compatible = not any((non_numeric, non_integer, outside, nulls))
            valid = numeric.notna() & (numeric % 1 == 0) & numeric.between(0, 4294967295)
            ref_values = set(reference[table][column].dropna().astype("int64"))
            valid_values = numeric[valid].astype("int64")
            overlap = valid_values.isin(ref_values)
            result = {
                "dtype": str(series.dtype),
                "rows": len(series),
                "distinct_values": int(series.nunique()),
                "reference_distinct_values": len(ref_values),
                "native_integer_dtype": bool(pd.api.types.is_integer_dtype(series.dtype)),
                "non_numeric_values": non_numeric,
                "non_integer_values": non_integer,
                "outside_unsigned_range": outside,
                "zero_identifiers": int((numeric == 0).sum()),
                "null_values": nulls,
                "integer_compatible": compatible,
                "reference_subset_overlap_rows": int(overlap.sum()),
                "reference_subset_overlap_distinct": int(valid_values[overlap].nunique()),
            }
            if compatible and len(series):
                result.update(minimum=int(numeric.min()), maximum=int(numeric.max()))
            report[name] = result
    return report


VARIANTS = {'baseline': {}, 'categorical': {'marginals': {'max_levels': 2000}}, 'pairs': {'facts': {'pairs': 'poisson'}}, 'occupancy': {'facts': {'pairs': 'occupancy'}}, 'multiplicity': {'facts': {'pairs': 'poisson', 'multiplicity': 'block'}}, 'learning': {'segments': {'tables': {'customers': 16, 'orders': 16}}, 'copula': {'sample_rows': 3000}}, 'rejection': {'rules': {'max_rejection_rounds': 100}}, 'prior': {'marginals': {'dirichlet_prior': 0.125}}, 'cart': {'generator': 'cart'}}

# Combined sensitivity variants; keep original variants unchanged.
VARIANTS["combined"] = {"marginals": {"max_levels": 2000}, "facts": {"pairs": "occupancy"}}
VARIANTS["combined_rejection"] = {"marginals": {"max_levels": 2000}, "facts": {"pairs": "occupancy"}, "rules": {"max_rejection_rounds": 100}}

# Dynamic categorical capacity for scalability experiments.
VARIANTS["combined_dynamic"] = {
    "marginals": {"max_levels": 2000},
    "facts": {"pairs": "occupancy"}
}


def merge_settings(target, changes):
    for key, value in changes.items():
        if isinstance(value, dict):
            merge_settings(target.setdefault(key, {}), value)
        else:
            target[key] = value


def main():
    parser = argparse.ArgumentParser(
        description="Run controlled RelSynth integer experiment"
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
        "--generation-seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--scale",
        type=float,
        default=1.0,
    )

    parser.add_argument("--variant", choices=VARIANTS, required=True)

    args = parser.parse_args()

    if args.variant == "combined_dynamic":
        VARIANTS["combined_dynamic"]["marginals"]["max_levels"] = 2 * args.orders


    if args.orders <= 0 or args.scale <= 0:
        parser.error("Orders and scale must be positive")

    run_id = f"{args.variant}_{time.time_ns()}"

    reference_dir = (
        ROOT
        / "data"
        / "prepared_int"
        / f"orders_{args.orders}_seed_{args.seed}"
    )

    config_path = (
        ROOT
        / "config"
        / "relsynth_int"
        / (
            f"spec_controlled_{args.orders}"
            f"_seed_{args.seed}.yaml"
        )
    )

    run_dir = (
        ROOT
        / "results"
        / "relsynth_int"
        / f"orders_{args.orders}_seed_{args.seed}"
        / run_id
    )

    raw_dir = run_dir / "raw"

    run_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    report_path = run_dir / "report.json"

    total_start = time.perf_counter()

    report = {
        "method": "relsynth",
        "variant": args.variant,
        "settings_overrides": VARIANTS[args.variant],
        "identifier_type": "int",
        "external_postprocessing_applied": False,
        "relsynth_version": version("relsynth"),
        "python_version": sys.version,
        "run_id": run_id,
        "started_at": datetime.now().isoformat(),
        "reference_orders": args.orders,
        "reference_seed": args.seed,
        "generation_seed": args.generation_seed,
        "scale": args.scale,
        "status": "running",
        "timings_seconds": {},
    }

    stage = "configuration"

    try:

        # ---------------------------------------------
        # 1. Prepare run-specific configuration
        # ---------------------------------------------

        start = time.perf_counter()

        with config_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            spec = yaml.safe_load(file)

        spec["source"] = {
            "kind": "parquet",
            "path": reference_dir.as_posix(),
        }

        spec["target"] = {
            "kind": "parquet",
            "path": raw_dir.as_posix(),
        }

        spec.setdefault("synthesis", {})
        merge_settings(spec["synthesis"], VARIANTS[args.variant])

        spec["synthesis"]["seed"] = (
            args.generation_seed
        )

        spec["synthesis"]["scale"] = {
            "default": args.scale
        }

        run_config = run_dir / "spec.yaml"

        with run_config.open(
            "w",
            encoding="utf-8",
        ) as file:
            yaml.safe_dump(
                spec,
                file,
                sort_keys=False,
                allow_unicode=True,
            )

        report["timings_seconds"]["configuration"] = (
            time.perf_counter() - start
        )

        report["configuration"] = str(run_config)

        # ---------------------------------------------
        # 2. Load reference data
        # ---------------------------------------------

        stage = "reference_loading"

        start = time.perf_counter()

        reference = load_tables(reference_dir)

        report["timings_seconds"]["reference_loading"] = (
            time.perf_counter() - start
        )

        # ---------------------------------------------
        # 3. Validate RelSynth configuration
        # ---------------------------------------------

        stage = "configuration_validation"

        start = time.perf_counter()

        validation = subprocess.run(
            [
                str(RELSYNTH_EXE),
                "check",
                str(run_config),
                "--connect",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

        validation_log = (
            validation.stdout
            + "\n"
            + validation.stderr
        )

        (run_dir / "configuration_validation.log").write_text(
            validation_log,
            encoding="utf-8",
        )

        print(validation_log)

        report["timings_seconds"][
            "configuration_validation"
        ] = time.perf_counter() - start

        if validation.returncode != 0:
            raise RuntimeError(
                "RelSynth configuration validation failed"
            )

        # ---------------------------------------------
        # 4. Fit, sample, write and score
        # ---------------------------------------------

        stage = "relsynth_run"

        command = [
            str(RELSYNTH_EXE),
            "run",
            str(run_config),
            "--scale",
            str(args.scale),
            "--seed",
            str(args.generation_seed),
            "--datasets",
            "1",
            "--mode",
            "draw",
            "--no-privacy",
            "--no-privacy-check",
            "--report",
            str(run_dir / "scorecard.md"),
            "--bundle",
            str(run_dir / "diagnostics"),
            "--json",
            "--log-level",
            "info",
        ]

        report["command"] = command

        print("=" * 60)
        print("RELSYNTH SYNTHESIS")
        print("=" * 60)

        print(f"Run ID: {run_id}")
        print(f"Reference orders: {args.orders}")
        print(f"Generation seed: {args.generation_seed}")
        print(f"Scale: {args.scale}")
        print(f"Output: {raw_dir}")

        print("\nStarting RelSynth...\n", flush=True)

        start = time.perf_counter()

        stdout_path = run_dir / "relsynth_output.json"
        stderr_path = run_dir / "relsynth_progress.log"

        with stdout_path.open(
            "w",
            encoding="utf-8",
        ) as stdout_file:

            with stderr_path.open(
                "w",
                encoding="utf-8",
            ) as stderr_file:

                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdout=stdout_file,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )

                for line in process.stderr:
                    print(line, end="", flush=True)
                    stderr_file.write(line)
                    stderr_file.flush()

                process.stderr.close()

                return_code = process.wait()

        report["timings_seconds"]["relsynth_run"] = (
            time.perf_counter() - start
        )

        report["relsynth_exit_code"] = return_code

        # Exit code 1 indicates a failed quality gate.
        # Generated data may still be available.

        if return_code not in (0, 1):
            raise RuntimeError(
                f"RelSynth failed with exit code {return_code}"
            )

        report["internal_quality_gate_failed"] = (
            return_code == 1
        )

        # ---------------------------------------------
        # 5. Read RelSynth internal report
        # ---------------------------------------------

        stage = "internal_report"

        try:
            with stdout_path.open(
                "r",
                encoding="utf-8",
            ) as file:
                report["relsynth_internal_report"] = (
                    json.load(file)
                )

        except (json.JSONDecodeError, OSError) as error:
            report["internal_report_warning"] = str(error)

        # ---------------------------------------------
        # 6. Load generated raw data
        # ---------------------------------------------

        stage = "synthetic_loading"

        start = time.perf_counter()

        synthetic = load_tables(raw_dir)

        report["timings_seconds"]["synthetic_loading"] = (
            time.perf_counter() - start
        )

        # ---------------------------------------------
        # 7. Independent integrity validation
        # ---------------------------------------------

        stage = "integrity_validation"

        start = time.perf_counter()

        validation_report = validate_data(
            reference,
            synthetic,
        )

        report["validation"] = validation_report

        report["timings_seconds"]["integrity_validation"] = (
            time.perf_counter() - start
        )

        stage = "identifier_validation"
        start = time.perf_counter()
        identifiers = validate_integer_identifiers(reference, synthetic)
        report["identifier_validation"] = identifiers
        report["integer_identifiers_compatible"] = all(
            item["integer_compatible"] for item in identifiers.values()
        )
        report["all_identifiers_native_integer"] = all(
            item["native_integer_dtype"] for item in identifiers.values()
        )
        report["timings_seconds"]["identifier_validation"] = time.perf_counter() - start
        report["status"] = "completed"

    except (Exception, KeyboardInterrupt) as error:

        report["status"] = "failed"
        report["failed_stage"] = stage
        report["error"] = str(error)
        report["traceback"] = traceback.format_exc()

        print("\nEXPERIMENT FAILED")
        print(f"Stage: {stage}")
        print(f"Error: {error}")

    finally:

        report["finished_at"] = (
            datetime.now().isoformat()
        )

        report["timings_seconds"]["total"] = (
            time.perf_counter() - total_start
        )

        save_json(report_path, report)

        print("\n" + "=" * 60)
        print("EXPERIMENT REPORT")
        print("=" * 60)

        print(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
                default=str,
            )
        )

        print(f"\nReport saved: {report_path}")

    if report["status"] == "failed":
        sys.exit(1)


if __name__ == "__main__":
    main()
