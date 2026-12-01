
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

RUN_DIR = (
    ROOT
    / "results"
    / "hma_legacy"
    / "orders_1000_seed_42"
    / "1795484253975806000"
    / "raw"
)

METADATA_PATH = (
    ROOT
    / "config"
    / "hma"
    / "metadata_1000_seed_42.json"
)

ID_COLUMNS = {
    "customers": [
        "customer_id",
        "customer_unique_id",
    ],
    "orders": [
        "order_id",
        "customer_id",
    ],
    "products": [
        "product_id",
    ],
    "order_items": [
        "synthetic_item_id",
        "order_id",
        "product_id",
    ],
    "order_payments": [
        "synthetic_payment_id",
        "order_id",
    ],
}

metadata = json.loads(
    METADATA_PATH.read_text(encoding="utf-8")
)

for table, columns in ID_COLUMNS.items():
    df = pd.read_parquet(
        RUN_DIR / f"{table}.parquet"
    )

    print("\n" + "=" * 60)
    print(f"TABLE: {table}")
    print("=" * 60)

    for column in columns:
        if column not in df.columns:
            continue

        values = df[column]

        print(f"\nColumn: {column}")
        print(f"Rows: {len(values)}")
        print(f"Unique values: {values.nunique()}")
        print(f"Null values: {values.isna().sum()}")

        print("\nMetadata:")

        column_metadata = (
            metadata["tables"][table]["columns"]
            .get(column, {})
        )

        print(
            json.dumps(
                column_metadata,
                indent=2
            )
        )

        print("\nValue lengths:")

        print(
            values.dropna()
            .astype(str)
            .str.len()
            .value_counts()
            .head(10)
            .to_string()
        )

        print("\nMost frequent values:")

        print(
            values.value_counts(dropna=False)
            .head(10)
            .to_string()
        )

        print("\nFirst 10 values:")

        print(
            values.head(10).to_string(index=False)
        )
