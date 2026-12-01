
import hashlib
import hmac
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, URL, text


ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

SEED = 42

TABLES = [
    "customers",
    "orders",
    "products",
    "order_items",
    "order_payments",
]

LOCATION_COLUMNS = [
    "customer_zip_code_prefix",
    "customer_city",
    "customer_state",
]


def get_engine(database):
    return create_engine(
        URL.create(
            "mysql+pymysql",
            username="root",
            password=os.environ["MYSQL_ROOT_PASSWORD"],
            host="127.0.0.1",
            port=int(os.environ["MYSQL_PORT"]),
            database=database,
        )
    )


def mask_id(value, namespace):
    key = os.environ["MASKING_SECRET"].encode("utf-8")
    message = f"{namespace}:{value}".encode("utf-8")

    return hmac.new(
        key,
        message,
        hashlib.sha256,
    ).hexdigest()[:32]


def create_mapping(series, namespace):
    mapping = {
        value: mask_id(value, namespace)
        for value in series.unique()
    }

    if len(set(mapping.values())) != len(mapping):
        raise ValueError(f"ID collision: {namespace}")

    if set(mapping.keys()) & set(mapping.values()):
        raise ValueError(f"Original ID overlap: {namespace}")

    return mapping


def load_reference(engine):
    return {
        table: pd.read_sql_table(
            table,
            engine,
            coerce_float=False,
        )
        for table in TABLES
    }


def mask_data(reference):
    data = {
        table: df.copy(deep=True)
        for table, df in reference.items()
    }

    customers = data["customers"]
    orders = data["orders"]

    # Consistent replacement of customer IDs
    customer_mapping = create_mapping(
        customers["customer_id"],
        "customer_id",
    )

    customers["customer_id"] = (
        customers["customer_id"].map(customer_mapping)
    )

    orders["customer_id"] = (
        orders["customer_id"].map(customer_mapping)
    )

    # Preserve recurring customer relationships
    unique_mapping = create_mapping(
        customers["customer_unique_id"],
        "customer_unique_id",
    )

    customers["customer_unique_id"] = (
        customers["customer_unique_id"].map(unique_mapping)
    )

    # Joint permutation of geographical attributes
    rng = np.random.default_rng(SEED)

    permutation = rng.permutation(len(customers))

    customers[LOCATION_COLUMNS] = (
        customers[LOCATION_COLUMNS]
        .iloc[permutation]
        .to_numpy()
    )

    return data


def validate(reference, masked):
    keys = {
        "customers": ["customer_id"],
        "orders": ["order_id"],
        "products": ["product_id"],
        "order_items": ["order_id", "order_item_id"],
        "order_payments": [
            "order_id",
            "payment_sequential",
        ],
    }

    relationships = [
        ("orders", "customer_id", "customers"),
        ("order_items", "order_id", "orders"),
        ("order_items", "product_id", "products"),
        ("order_payments", "order_id", "orders"),
    ]

    report = {}

    for table in TABLES:
        df = masked[table]

        report[table] = {
            "rows": len(df),
            "expected_rows": len(reference[table]),
            "duplicate_keys": int(
                df.duplicated(keys[table]).sum()
            ),
            "null_keys": int(
                df[keys[table]].isna().any(axis=1).sum()
            ),
        }

        if len(df) != len(reference[table]):
            raise ValueError(f"Row count mismatch: {table}")

        if report[table]["duplicate_keys"]:
            raise ValueError(f"Duplicate keys: {table}")

        if report[table]["null_keys"]:
            raise ValueError(f"Missing keys: {table}")

    for child, column, parent in relationships:
        invalid = int(
            (
                ~masked[child][column].isin(
                    masked[parent][column]
                )
            ).sum()
        )

        report[child][f"invalid_{column}"] = invalid

        if invalid:
            raise ValueError(
                f"Invalid foreign keys: {child}.{column}"
            )

    return report


def save_masked(reference_engine, target_engine, data):
    with target_engine.begin() as conn:

        # Create tables using the reference schema
        for table in TABLES:
            conn.execute(text(
                f"CREATE TABLE IF NOT EXISTS `{table}` "
                f"LIKE `olist_reference`.`{table}`"
            ))

        # Prevent accidental overwriting
        for table in TABLES:
            count = conn.execute(text(
                f"SELECT COUNT(*) FROM `{table}`"
            )).scalar_one()

            if count != 0:
                raise RuntimeError(
                    "Masked database is not empty."
                )

        # Insert masked records
        for table in TABLES:
            print(f"Writing {table}...")

            data[table].to_sql(
                table,
                conn,
                if_exists="append",
                index=False,
                chunksize=1000,
                method="multi",
            )

            count = conn.execute(text(
                f"SELECT COUNT(*) FROM `{table}`"
            )).scalar_one()

            if count != len(data[table]):
                raise RuntimeError(
                    f"Import incomplete: {table}"
                )


def main():
    if not os.getenv("MASKING_SECRET"):
        raise RuntimeError("MASKING_SECRET is missing.")

    reference_engine = get_engine("olist_reference")
    target_engine = get_engine("olist_masked")

    start_total = time.perf_counter()

    start = time.perf_counter()
    reference = load_reference(reference_engine)
    load_time = time.perf_counter() - start

    start = time.perf_counter()
    masked = mask_data(reference)
    masking_time = time.perf_counter() - start

    start = time.perf_counter()
    validation = validate(reference, masked)
    validation_time = time.perf_counter() - start

    start = time.perf_counter()
    save_masked(reference_engine, target_engine, masked)
    write_time = time.perf_counter() - start

    total_time = time.perf_counter() - start_total

    report = {
        "method": "rule_based_masking",
        "seed": SEED,
        "timing_seconds": {
            "load": load_time,
            "masking": masking_time,
            "validation": validation_time,
            "database_write": write_time,
            "total": total_time,
        },
        "validation": validation,
    }

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    report_path = results_dir / "masking_report.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))
    print("Masking completed successfully.")


if __name__ == "__main__":
    main()
