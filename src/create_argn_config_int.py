
import argparse
import json
from pathlib import Path

import pandas as pd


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

FOREIGN_KEYS = {
    "customers": [],
    "products": [],
    "orders": [
        {
            "column": "customer_id",
            "referenced_table": "customers",
            "is_context": True,
        }
    ],
    "order_items": [
        {
            "column": "order_id",
            "referenced_table": "orders",
            "is_context": True,
        },
        {
            "column": "product_id",
            "referenced_table": "products",
            "is_context": False,
        },
    ],
    "order_payments": [
        {
            "column": "order_id",
            "referenced_table": "orders",
            "is_context": True,
        }
    ],
}

COLUMN_ENCODINGS = {
    "customers": {
        "customer_unique_id": "TABULAR_CATEGORICAL",
        "customer_zip_code_prefix": "TABULAR_CATEGORICAL",
        "customer_city": "TABULAR_CATEGORICAL",
        "customer_state": "TABULAR_CATEGORICAL",
    },
    "orders": {
        "order_status": "TABULAR_CATEGORICAL",
        "order_purchase_timestamp": "TABULAR_DATETIME",
        "order_approved_at": "TABULAR_DATETIME",
        "order_delivered_carrier_date": "TABULAR_DATETIME",
        "order_delivered_customer_date": "TABULAR_DATETIME",
        "order_estimated_delivery_date": "TABULAR_DATETIME",
    },
    "products": {
        "product_category_name": "TABULAR_CATEGORICAL",
        "product_name_lenght": "TABULAR_NUMERIC_AUTO",
        "product_description_lenght": "TABULAR_NUMERIC_AUTO",
        "product_photos_qty": "TABULAR_NUMERIC_AUTO",
        "product_weight_g": "TABULAR_NUMERIC_AUTO",
        "product_length_cm": "TABULAR_NUMERIC_AUTO",
        "product_height_cm": "TABULAR_NUMERIC_AUTO",
        "product_width_cm": "TABULAR_NUMERIC_AUTO",
    },
    "order_items": {
        "order_item_id": "TABULAR_NUMERIC_AUTO",
        "seller_id": "TABULAR_CATEGORICAL",
        "shipping_limit_date": "TABULAR_DATETIME",
        "price": "TABULAR_NUMERIC_AUTO",
        "freight_value": "TABULAR_NUMERIC_AUTO",
    },
    "order_payments": {
        "payment_sequential": "TABULAR_NUMERIC_AUTO",
        "payment_type": "TABULAR_CATEGORICAL",
        "payment_installments": "TABULAR_NUMERIC_AUTO",
        "payment_value": "TABULAR_NUMERIC_AUTO",
    },
}

MODEL_CONFIGURATION = {
    "model": "MOSTLY_AI/Medium",
    "max_training_time": 10,
    "max_epochs": 100,
    "max_sequence_window": 100,
    "enable_flexible_generation": True,
    "value_protection": False,
    "differential_privacy": None,
    "enable_model_report": True,
}


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--orders", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--training-seed", type=int, default=42)
    parser.add_argument("--generation-seed", type=int, default=42)

    args = parser.parse_args()

    dataset_name = f"orders_{args.orders}_seed_{args.seed}"

    input_dir = ROOT / "data" / "prepared_int" / dataset_name

    config_dir = ROOT / "config" / "argn_int" / dataset_name

    training_dir = config_dir / "training_data"

    if config_dir.exists():
        raise FileExistsError(
            f"Configuration already exists: {config_dir}"
        )

    data = {}

    for table in TABLES:
        path = input_dir / f"{table}.parquet"

        if not path.exists():
            raise FileNotFoundError(path)

        data[table] = pd.read_parquet(path)

    config_dir.mkdir(parents=True)
    training_dir.mkdir()

    generator_config = {
        "name": f"olist_argn_int_{args.orders}",
        "description": "Olist relational integer pilot",
        "random_state": args.training_seed,
        "tables": [],
    }

    generation_config = {
        "name": f"olist_argn_int_{args.orders}_synthetic",
        "random_state": args.generation_seed,
        "tables": [],
    }

    preparation_report = {
        "dataset": dataset_name,
        "reference_directory": str(input_dir),
        "subset_seed": args.seed,
        "training_seed": args.training_seed,
        "generation_seed": args.generation_seed,
        "tables": {},
    }

    for table in TABLES:

        df = data[table].copy()

        original_columns = list(df.columns)

        # Temporary primary keys for composite-key tables.
        if table == "order_items":
            df["synthetic_item_id"] = range(1, len(df) + 1)

        elif table == "order_payments":
            df["synthetic_payment_id"] = range(1, len(df) + 1)

        primary_key = PRIMARY_KEYS[table]

        # Ensure integer representation of primary and foreign keys.
        key_columns = [primary_key]

        key_columns.extend(
            fk["column"] for fk in FOREIGN_KEYS[table]
        )

        for column in key_columns:

            values = pd.to_numeric(df[column], errors="raise")

            if values.isna().any():
                raise ValueError(
                    f"Null identifier: {table}.{column}"
                )

            if ((values % 1) != 0).any():
                raise ValueError(
                    f"Non-integer identifier: {table}.{column}"
                )

            if ((values < 1) | (values > 4294967295)).any():
                raise ValueError(
                    f"Invalid identifier range: {table}.{column}"
                )

            df[column] = values.astype("int64")

        if df[primary_key].duplicated().any():
            raise ValueError(
                f"Duplicate primary key: {table}.{primary_key}"
            )

        # Explicitly configure non-key attributes.
        # Include primary and foreign keys in the column configuration.
        columns = [
            {
                "name": column,
                "model_encoding_type": "AUTO",
            }
            for column in dict.fromkeys(key_columns)
        ]

# Explicitly configure non-key attributes.

        for column, encoding in COLUMN_ENCODINGS[table].items():

            if column not in df.columns:
                raise ValueError(
                    f"Missing column: {table}.{column}"
                )

            if encoding == "TABULAR_CATEGORICAL":
                df[column] = df[column].astype("string")

            elif encoding.startswith("TABULAR_NUMERIC"):
                df[column] = pd.to_numeric(
                    df[column],
                    errors="raise",
                )

            elif encoding == "TABULAR_DATETIME":
                df[column] = pd.to_datetime(
                    df[column],
                    errors="raise",
                )

            columns.append({
                "name": column,
                "model_encoding_type": encoding,
            })

        training_path = training_dir / f"{table}.parquet"

        df.to_parquet(training_path, index=False)

        generator_config["tables"].append({
            "name": table,
            "data": str(training_path),
            "primary_key": primary_key,
            "foreign_keys": FOREIGN_KEYS[table],
            "columns": columns,
            "tabular_model_configuration": (
                MODEL_CONFIGURATION.copy()
            ),
        })

        generation_settings = {
            "sampling_temperature": 1.0,
            "sampling_top_p": 1.0,
            "enable_data_report": True,
        }

        # Only independent tables receive a fixed sample size.
        if table in ["customers", "products"]:
            generation_settings["sample_size"] = len(df)

        generation_config["tables"].append({
            "name": table,
            "configuration": generation_settings,
        })

        preparation_report["tables"][table] = {
            "rows": len(df),
            "original_columns": original_columns,
            "training_columns": list(df.columns),
            "primary_key": primary_key,
            "foreign_keys": FOREIGN_KEYS[table],
            "dtypes": {
                column: str(dtype)
                for column, dtype in df.dtypes.items()
            },
        }

        print(
            f"{table}: "
            f"{len(df)} rows, "
            f"{len(df.columns)} columns"
        )

    preparation_report["total_rows"] = sum(
        len(df) for df in data.values()
    )

    files = {
        "generator_config.json": generator_config,
        "generation_config.json": generation_config,
        "preparation_report.json": preparation_report,
    }

    for filename, content in files.items():

        path = config_dir / filename

        with path.open("w", encoding="utf-8") as file:
            json.dump(
                content,
                file,
                indent=2,
                ensure_ascii=False,
            )

        print(f"Saved: {path}")

    print("\nConfiguration successfully created.")
    print(
        "Total training rows:",
        preparation_report["total_rows"],
    )


if __name__ == "__main__":
    main()
