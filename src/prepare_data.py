
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine, URL


ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")


DATA_VARIANTS = {
    "hash": {
        "database": "olist_reference",
        "output_directory": "prepared",
    },
    "int": {
        "database": "olist_reference_int",
        "output_directory": "prepared_int",
    },
}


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


IDENTIFIER_GROUPS = {
    "customer": [
        ("customers", "customer_id"),
        ("orders", "customer_id"),
    ],
    "unique_customer": [
        ("customers", "customer_unique_id"),
    ],
    "order": [
        ("orders", "order_id"),
        ("order_items", "order_id"),
        ("order_payments", "order_id"),
    ],
    "product": [
        ("products", "product_id"),
        ("order_items", "product_id"),
    ],
    "seller": [
        ("order_items", "seller_id"),
    ],
}


def get_engine(database):

    return create_engine(
        URL.create(
            "mysql+pymysql",
            username="root",
            password=os.environ["MYSQL_ROOT_PASSWORD"],
            host="127.0.0.1",
            port=int(os.environ["MYSQL_PORT"]),
            database=database,
            query={"charset": "utf8mb4"},
        ),
        pool_pre_ping=True,
    )


def load_reference(database):

    engine = get_engine(database)
    data = {}

    try:

        with engine.connect() as connection:

            for table in TABLES:

                print(f"Loading {database}.{table}...")

                df = pd.read_sql_table(
                    table,
                    connection,
                    coerce_float=False,
                )

                data[table] = (
                    df.sort_values(
                        PRIMARY_KEYS[table]
                    )
                    .reset_index(drop=True)
                )

                print(f"  Rows: {len(df):,}")

    finally:

        engine.dispose()

    return data


def prepare_integer_types(data):

    for group, columns in IDENTIFIER_GROUPS.items():

        for table, column in columns:

            values = pd.to_numeric(
                data[table][column],
                errors="raise",
            )

            non_null = values.dropna()

            if (non_null % 1 != 0).any():

                raise ValueError(
                    f"Non-integer identifier: "
                    f"{table}.{column}"
                )

            if (
                (non_null < 1).any()
                or (non_null > 4294967295).any()
            ):

                raise ValueError(
                    f"Identifier outside UInt32 range: "
                    f"{table}.{column}"
                )

            data[table][column] = values.astype(
                "UInt32"
            )

    return data


def create_subset(reference, number_of_orders, seed):

    total_orders = len(reference["orders"])

    if not 1 <= number_of_orders <= total_orders:

        raise ValueError(
            f"Number of orders must be between "
            f"1 and {total_orders}."
        )

    if number_of_orders == total_orders:

        return {
            table: df.copy()
            for table, df in reference.items()
        }

    rng = np.random.default_rng(seed)

    # Identical permutation for nested subsets.
    permutation = rng.permutation(total_orders)

    selected_orders = (
        reference["orders"]
        .iloc[permutation[:number_of_orders]]
        .copy()
    )

    order_ids = selected_orders["order_id"]

    customer_ids = selected_orders["customer_id"]

    selected_customers = reference["customers"][
        reference["customers"]["customer_id"].isin(
            customer_ids
        )
    ].copy()

    selected_items = reference["order_items"][
        reference["order_items"]["order_id"].isin(
            order_ids
        )
    ].copy()

    product_ids = selected_items["product_id"]

    selected_products = reference["products"][
        reference["products"]["product_id"].isin(
            product_ids
        )
    ].copy()

    selected_payments = reference["order_payments"][
        reference["order_payments"]["order_id"].isin(
            order_ids
        )
    ].copy()

    data = {
        "customers": selected_customers,
        "orders": selected_orders,
        "products": selected_products,
        "order_items": selected_items,
        "order_payments": selected_payments,
    }

    return {
        table: df.sort_values(
            PRIMARY_KEYS[table]
        ).reset_index(drop=True)
        for table, df in data.items()
    }


def validate_data(data):

    report = {}

    for table, df in data.items():

        keys = PRIMARY_KEYS[table]

        duplicates = int(
            df.duplicated(keys).sum()
        )

        null_keys = int(
            df[keys].isna().any(axis=1).sum()
        )

        report[table] = {
            "rows": len(df),
            "duplicate_keys": duplicates,
            "null_keys": null_keys,
        }

        if duplicates or null_keys:

            raise ValueError(
                f"Invalid primary keys in {table}"
            )

    for child, column, parent in RELATIONSHIPS:

        valid = (
            data[child][column].notna()
            & data[child][column].isin(
                data[parent][column]
            )
        )

        invalid = int((~valid).sum())

        report[child][
            f"invalid_{column}"
        ] = invalid

        if invalid:

            raise ValueError(
                f"Invalid relationship: "
                f"{child}.{column} -> {parent}"
            )

    return report


def profile_identifiers(data):

    report = {}

    for group, columns in IDENTIFIER_GROUPS.items():

        for table, column in columns:

            series = data[table][column]

            report[f"{table}.{column}"] = {
                "dtype": str(series.dtype),
                "rows": len(series),
                "distinct_values": int(
                    series.nunique()
                ),
                "null_values": int(
                    series.isna().sum()
                ),
            }

            if pd.api.types.is_integer_dtype(
                series.dtype
            ):

                report[f"{table}.{column}"].update({
                    "minimum": (
                        int(series.min())
                        if series.notna().any()
                        else None
                    ),
                    "maximum": (
                        int(series.max())
                        if series.notna().any()
                        else None
                    ),
                })

    return report


def verify_hash_equivalence(
    integer_data,
    number_of_orders,
    seed,
):

    hash_directory = (
        ROOT
        / "data"
        / "prepared"
        / f"orders_{number_of_orders}_seed_{seed}"
    )

    if not hash_directory.exists():

        return {
            "status": "skipped",
            "reason": "No corresponding hash subset exists.",
        }

    print("\nVerifying equivalence with hash subset...")

    restored = {
        table: df.copy(deep=True)
        for table, df in integer_data.items()
    }

    # Restore original hash identifiers using
    # the mappings of the full reference dataset.

    for group, columns in IDENTIFIER_GROUPS.items():

        mapping_path = (
            ROOT
            / "data"
            / "mappings"
            / f"{group}.parquet"
        )

        if not mapping_path.exists():

            raise FileNotFoundError(mapping_path)

        mapping_frame = pd.read_parquet(
            mapping_path
        )

        if (
            mapping_frame["integer_id"].isna().any()
            or mapping_frame["original_id"].isna().any()
            or mapping_frame["integer_id"].duplicated().any()
            or mapping_frame["original_id"].duplicated().any()
        ):

            raise ValueError(
                f"Invalid mapping: {group}"
            )

        reverse_mapping = dict(
            zip(
                mapping_frame["integer_id"],
                mapping_frame["original_id"],
            )
        )

        for table, column in columns:

            before = restored[table][column]

            after = before.map(reverse_mapping)

            if not before.isna().equals(after.isna()):

                raise ValueError(
                    f"Unmapped identifiers: "
                    f"{table}.{column}"
                )

            restored[table][column] = after

    report = {
        "status": "verified",
        "reference_directory": str(hash_directory),
        "tables": {},
        "all_tables_equivalent": True,
    }

    # Compare every value in every table.

    for table in TABLES:

        hash_data = pd.read_parquet(
            hash_directory / f"{table}.parquet"
        )

        hash_data = (
            hash_data
            .sort_values(PRIMARY_KEYS[table])
            .reset_index(drop=True)
        )

        restored_data = (
            restored[table]
            .sort_values(PRIMARY_KEYS[table])
            .reset_index(drop=True)
        )

        pd.testing.assert_frame_equal(
            hash_data,
            restored_data,
            check_dtype=False,
            check_exact=True,
        )

        report["tables"][table] = {
            "rows": len(hash_data),
            "equivalent": True,
        }

        print(
            f"  {table}: "
            f"{len(hash_data):,} identical rows"
        )

    return report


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

        print(
            f"Saved {table}: {len(df):,} rows"
        )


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
        "--id-type",
        choices=["hash", "int"],
        default="hash",
        help="Identifier representation.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing subset.",
    )

    args = parser.parse_args()

    start = time.perf_counter()

    timings = {}

    variant = DATA_VARIANTS[args.id_type]

    database = variant["database"]

    output_dir = (
        ROOT
        / "data"
        / variant["output_directory"]
        / f"orders_{args.orders}_seed_{args.seed}"
    )

    if (
        output_dir.exists()
        and any(output_dir.iterdir())
        and not args.overwrite
    ):

        raise FileExistsError(
            f"Output directory already contains files: "
            f"{output_dir}. "
            f"Use --overwrite only if intended."
        )

    print("=" * 60)
    print("DATA PREPARATION")
    print("=" * 60)

    print(f"Database: {database}")
    print(f"Identifier type: {args.id_type}")
    print(f"Requested orders: {args.orders:,}")
    print(f"Seed: {args.seed}")
    print(f"Output: {output_dir}\n")

    stage_start = time.perf_counter()

    reference = load_reference(database)

    if args.id_type == "int":

        reference = prepare_integer_types(
            reference
        )

    timings["data_loading"] = (
        time.perf_counter() - stage_start
    )

    stage_start = time.perf_counter()

    validate_data(reference)

    timings["reference_validation"] = (
        time.perf_counter() - stage_start
    )

    stage_start = time.perf_counter()

    data = create_subset(
        reference,
        args.orders,
        args.seed,
    )

    timings["subset_creation"] = (
        time.perf_counter() - stage_start
    )

    stage_start = time.perf_counter()

    validation = validate_data(data)

    identifier_profile = profile_identifiers(data)

    timings["subset_validation"] = (
        time.perf_counter() - stage_start
    )

    equivalence = {
        "status": "not_applicable",
    }

    if args.id_type == "int":

        stage_start = time.perf_counter()

        equivalence = verify_hash_equivalence(
            data,
            args.orders,
            args.seed,
        )

        timings["hash_equivalence_validation"] = (
            time.perf_counter() - stage_start
        )

    stage_start = time.perf_counter()

    save_data(data, output_dir)

    timings["data_saving"] = (
        time.perf_counter() - stage_start
    )

    timings["total"] = (
        time.perf_counter() - start
    )

    report = {
        "source_database": database,
        "identifier_type": args.id_type,
        "requested_orders": args.orders,
        "seed": args.seed,
        "total_rows": sum(
            len(df) for df in data.values()
        ),
        "validation": validation,
        "identifier_profile": identifier_profile,
        "hash_equivalence": equivalence,
        "timings_seconds": timings,
        "status": "completed",
    }

    report_path = output_dir / "profile.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 60)
    print("DATA PREPARATION REPORT")
    print("=" * 60)

    print(json.dumps(report, indent=2))

    print(f"\nReport saved: {report_path}")

    print("Data preparation completed successfully.")


if __name__ == "__main__":
    main()
