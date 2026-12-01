
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine, URL


ROOT = Path(__file__).resolve().parents[1]

load_dotenv(ROOT / ".env")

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


def get_engine():
    return create_engine(
        URL.create(
            "mysql+pymysql",
            username="root",
            password=os.environ["MYSQL_ROOT_PASSWORD"],
            host="127.0.0.1",
            port=int(os.environ["MYSQL_PORT"]),
            database="olist_reference",
        )
    )


def load_reference():

    engine = get_engine()
    data = {}

    try:
        for table in TABLES:

            print(f"Loading {table}...")

            df = pd.read_sql_table(
                table,
                engine,
                coerce_float=False,
            )

            data[table] = (
                df.sort_values(PRIMARY_KEYS[table])
                .reset_index(drop=True)
            )

    finally:
        engine.dispose()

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

    # Use the same permutation for nested subsets.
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

        if invalid:
            raise ValueError(
                f"Invalid relationship: "
                f"{child}.{column} -> {parent}"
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
            f"Saved {table}: {len(df)} rows"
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

    args = parser.parse_args()

    reference = load_reference()

    data = create_subset(
        reference,
        args.orders,
        args.seed,
    )

    validation = validate_data(data)

    output_dir = (
        ROOT
        / "data"
        / "prepared"
        / f"orders_{args.orders}_seed_{args.seed}"
    )

    save_data(data, output_dir)

    report = {
        "requested_orders": args.orders,
        "seed": args.seed,
        "total_rows": sum(
            len(df) for df in data.values()
        ),
        "validation": validation,
    }

    report_path = output_dir / "profile.json"

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(report, indent=2))

    print("Data preparation completed successfully.")


if __name__ == "__main__":
    main()
