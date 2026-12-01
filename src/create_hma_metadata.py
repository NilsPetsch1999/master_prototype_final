
import argparse
from pathlib import Path

import pandas as pd

from sdv.metadata import Metadata


ROOT = Path(__file__).resolve().parents[1]

TABLES = [
    "customers",
    "orders",
    "products",
    "order_items",
    "order_payments",
]

PRIMARY_KEYS = {
    "customers": "customer_id",
    "orders": "order_id",
    "products": "product_id",
    "order_items": "synthetic_item_id",
    "order_payments": "synthetic_payment_id",
}

RELATIONSHIPS = [
    ("customers", "customer_id", "orders", "customer_id"),
    ("orders", "order_id", "order_items", "order_id"),
    ("products", "product_id", "order_items", "product_id"),
    ("orders", "order_id", "order_payments", "order_id"),
]

COLUMN_TYPES = {
    "customers": {
        "customer_id": "id",
        "customer_unique_id": "categorical",
        "customer_zip_code_prefix": "categorical",
        "customer_city": "categorical",
        "customer_state": "categorical",
    },
    "orders": {
        "order_id": "id",
        "customer_id": "id",
        "order_status": "categorical",
        "order_purchase_timestamp": "datetime",
        "order_approved_at": "datetime",
        "order_delivered_carrier_date": "datetime",
        "order_delivered_customer_date": "datetime",
        "order_estimated_delivery_date": "datetime",
    },
    "products": {
        "product_id": "id",
        "product_category_name": "categorical",
        "product_name_lenght": "numerical",
        "product_description_lenght": "numerical",
        "product_photos_qty": "numerical",
        "product_weight_g": "numerical",
        "product_length_cm": "numerical",
        "product_height_cm": "numerical",
        "product_width_cm": "numerical",
    },
    "order_items": {
        "synthetic_item_id": "id",
        "order_id": "id",
        "order_item_id": "numerical",
        "product_id": "id",
        "seller_id": "categorical",
        "shipping_limit_date": "datetime",
        "price": "numerical",
        "freight_value": "numerical",
    },
    "order_payments": {
        "synthetic_payment_id": "id",
        "order_id": "id",
        "payment_sequential": "numerical",
        "payment_type": "categorical",
        "payment_installments": "numerical",
        "payment_value": "numerical",
    },
}


def load_data(input_dir):

    data = {}

    for table in TABLES:

        path = input_dir / f"{table}.parquet"

        print(f"Loading {table}...")

        data[table] = pd.read_parquet(path)

    return data


def prepare_hma_data(data):

    data = {
        table: df.copy()
        for table, df in data.items()
    }

    data["order_items"]["synthetic_item_id"] = [
        f"ITEM_{i:08d}"
        for i in range(len(data["order_items"]))
    ]

    data["order_payments"]["synthetic_payment_id"] = [
        f"PAYMENT_{i:08d}"
        for i in range(len(data["order_payments"]))
    ]

    for table, columns in COLUMN_TYPES.items():

        for column, sdtype in columns.items():

            if sdtype == "numerical":

                data[table][column] = pd.to_numeric(
                    data[table][column],
                    errors="raise",
                )

            elif sdtype == "datetime":

                data[table][column] = pd.to_datetime(
                    data[table][column],
                    errors="raise",
                )

    for table in TABLES:
        data[table] = data[table][list(COLUMN_TYPES[table].keys())]
        
    return data


def create_metadata(data):

    metadata = Metadata()

    for table in TABLES:

        metadata.add_table(table_name=table)

        for column, sdtype in COLUMN_TYPES[table].items():

            parameters = {
                "table_name": table,
                "column_name": column,
                "sdtype": sdtype,
            }

            if sdtype == "id":

                if column == "synthetic_item_id":

                    parameters["regex_format"] = (
                        r"ITEM_[0-9]{8}"
                    )

                elif column == "synthetic_payment_id":

                    parameters["regex_format"] = (
                        r"PAYMENT_[0-9]{8}"
                    )

                else:

                    parameters["regex_format"] = (
                        r"[0-9a-f]{32}"
                    )

            metadata.add_column(**parameters)

        metadata.set_primary_key(
            table_name=table,
            column_name=PRIMARY_KEYS[table],
        )

    for parent, pk, child, fk in RELATIONSHIPS:

        metadata.add_relationship(
            parent_table_name=parent,
            child_table_name=child,
            parent_primary_key=pk,
            child_foreign_key=fk,
        )

    metadata.validate()

    metadata.validate_data(data=data)

    return metadata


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

    input_dir = (
        ROOT
        / "data"
        / "prepared"
        / f"orders_{args.orders}_seed_{args.seed}"
    )

    data = load_data(input_dir)

    data = prepare_hma_data(data)

    print("Creating HMA metadata...")

    metadata = create_metadata(data)

    output_dir = (
        ROOT
        / "config"
        / "hma"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_dir
        / f"metadata_{args.orders}_seed_{args.seed}.json"
    )

    metadata.save_to_json(
        filepath=str(output_path),
        mode="overwrite",
    )

    print(f"Metadata saved to: {output_path}")

    for table, df in data.items():

        print(
            f"{table}: "
            f"{len(df)} rows, "
            f"{len(df.columns)} columns"
        )

    print("Metadata validation successful.")


if __name__ == "__main__":
    main()
