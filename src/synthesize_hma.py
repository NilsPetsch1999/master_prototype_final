
import argparse
import json
import time
from pathlib import Path

from sdv.metadata import Metadata
from sdv.multi_table import HMASynthesizer

from create_hma_metadata import (
    load_data,
    prepare_hma_data,
)

from prepare_data import (
    PRIMARY_KEYS,
    RELATIONSHIPS,
)


ROOT = Path(__file__).resolve().parents[1]


def validate_synthetic(data, reference):

    report = {}

    for table, df in data.items():

        keys = PRIMARY_KEYS[table]

        report[table] = {
            "reference_rows": len(reference[table]),
            "synthetic_rows": len(df),
            "row_count_difference": (
                len(df) - len(reference[table])
            ),
            "duplicate_keys": int(
                df.duplicated(keys).sum()
            ),
            "null_keys": int(
                df[keys].isna().any(axis=1).sum()
            ),
        }

    for child, column, parent in RELATIONSHIPS:

        invalid = int(
            (
                ~data[child][column].isin(
                    data[parent][column]
                )
            ).sum()
        )

        report[child][
            f"invalid_{column}"
        ] = invalid

    return report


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
        "--scale",
        type=float,
        default=1.0,
    )

    args = parser.parse_args()

    dataset_name = (
        f"orders_{args.orders}_seed_{args.seed}"
    )

    input_dir = (
        ROOT / "data" / "prepared" / dataset_name
    )

    metadata_path = (
        ROOT
        / "config"
        / "hma"
        / f"metadata_{args.orders}_seed_{args.seed}.json"
    )

    run_id = str(time.time_ns())

    output_dir = (
        ROOT / "results" / "hma"
        / dataset_name / run_id
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    total_start = time.perf_counter()

    # 1. Load and prepare training data.

    print("Loading training data...")

    start = time.perf_counter()

    reference = load_data(input_dir)

    training_data = prepare_hma_data(reference)

    metadata = Metadata.load_from_json(
        filepath=str(metadata_path)
    )

    metadata.validate_data(data=training_data)

    preparation_time = time.perf_counter() - start

    # 2. Initialize the synthesizer.

    print("Initializing HMA synthesizer...")

    start = time.perf_counter()

    synthesizer = HMASynthesizer(
        metadata=metadata,
        verbose=True,
    )

    initialization_time = time.perf_counter() - start

    # 3. Train the model.

    print("Starting HMA training...")

    start = time.perf_counter()

    synthesizer.fit(training_data)

    training_time = time.perf_counter() - start

    print(
        f"Training completed in "
        f"{training_time:.2f} seconds."
    )

    # 4. Generate synthetic data.

    print("Generating synthetic data...")

    start = time.perf_counter()

    synthetic_data = synthesizer.sample(
        scale=args.scale
    )

    generation_time = time.perf_counter() - start

    print(
        f"Generation completed in "
        f"{generation_time:.2f} seconds."
    )

    # 5. Save original generated output.

    start = time.perf_counter()

    raw_dir = output_dir / "raw"

    raw_dir.mkdir(exist_ok=True)

    for table, df in synthetic_data.items():

        df.to_parquet(
            raw_dir / f"{table}.parquet",
            index=False,
        )

    raw_save_time = time.perf_counter() - start

    # 6. Restore original schema.

    start = time.perf_counter()

    restored_data = {}

    for table, df in synthetic_data.items():

        restored_data[table] = df[
            reference[table].columns.tolist()
        ].copy()

    restoration_time = time.perf_counter() - start

    # 7. Validate original relational structure.

    print("Validating synthetic data...")

    start = time.perf_counter()

    validation = validate_synthetic(
        restored_data,
        reference,
    )

    validation_time = time.perf_counter() - start

    # 8. Save restored data.

    start = time.perf_counter()

    restored_dir = output_dir / "restored"

    restored_dir.mkdir(exist_ok=True)

    for table, df in restored_data.items():

        df.to_parquet(
            restored_dir / f"{table}.parquet",
            index=False,
        )

        print(
            f"Saved {table}: {len(df)} rows"
        )

    restored_save_time = time.perf_counter() - start

    total_time = time.perf_counter() - total_start

    # 9. Create experiment report.

    report = {
        "method": "SDV_HMA",
        "run_id": run_id,
        "requested_training_orders": args.orders,
        "subset_seed": args.seed,
        "scale": args.scale,
        "reference_total_rows": sum(
            len(df) for df in reference.values()
        ),
        "synthetic_total_rows": sum(
            len(df) for df in restored_data.values()
        ),
        "timing_seconds": {
            "preparation": preparation_time,
            "initialization": initialization_time,
            "training": training_time,
            "generation": generation_time,
            "raw_save": raw_save_time,
            "schema_restoration": restoration_time,
            "validation": validation_time,
            "restored_save": restored_save_time,
            "total": total_time,
        },
        "validation": validation,
    }

    report_path = output_dir / "report.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))

    print(f"Results saved to: {output_dir}")

    print("HMA synthesis completed successfully.")


if __name__ == "__main__":
    main()
