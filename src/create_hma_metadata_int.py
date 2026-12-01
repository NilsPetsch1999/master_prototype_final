
import argparse
from pathlib import Path

import pandas as pd
import sdv

from sdv.metadata import MultiTableMetadata

from create_hma_metadata import (
    TABLES,
    PRIMARY_KEYS,
    RELATIONSHIPS,
    COLUMN_TYPES,
    load_data,
)


ROOT = Path(__file__).resolve().parents[1]


INTEGER_IDENTIFIER_COLUMNS = {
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
        "seller_id",
    ],
    "order_payments": [
        "synthetic_payment_id",
        "order_id",
    ],
}


def prepare_hma_data(data):

    data = {
        table: df.copy(deep=True)
        for table, df in data.items()
    }

    # Technical surrogate keys for HMA.

    data["order_items"]["synthetic_item_id"] = range(
        1,
        len(data["order_items"]) + 1,
    )

    data["order_payments"]["synthetic_payment_id"] = range(
        1,
        len(data["order_payments"]) + 1,
    )

    # Convert nullable UInt32 identifiers to int64
    # for compatibility with older SDV/RDT versions.

    for table, columns in INTEGER_IDENTIFIER_COLUMNS.items():

        for column in columns:

            values = pd.to_numeric(
                data[table][column],
                errors="raise",
            )

            if values.isna().any():

                raise ValueError(
                    f"NULL identifier: {table}.{column}"
                )

            if (values % 1 != 0).any():

                raise ValueError(
                    f"Non-integer identifier: "
                    f"{table}.{column}"
                )

            if (
                (values < 1).any()
                or (values > 4294967295).any()
            ):

                raise ValueError(
                    f"Identifier outside valid range: "
                    f"{table}.{column}"
                )

            data[table][column] = values.astype(
                "int64"
            )

    # Preserve the original semantic classification.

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

    # Preserve column order used in the previous pilot.

    for table in TABLES:

        data[table] = data[table][
            list(COLUMN_TYPES[table].keys())
        ]

    return data


def create_metadata(data):

    metadata = MultiTableMetadata()

    for table in TABLES:

        metadata.add_table(
            table_name=table
        )

        for column, sdtype in COLUMN_TYPES[table].items():

            parameters = {
                "table_name": table,
                "column_name": column,
                "sdtype": sdtype,
            }

            # No regex_format for integer identifiers.

            metadata.add_column(
                **parameters
            )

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

    metadata.validate_data(
        data=data
    )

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

    if sdv.__version__ != "1.17.0":

        raise RuntimeError(
            f"Expected SDV 1.17.0, "
            f"found {sdv.__version__}."
        )

    input_dir = (
        ROOT
        / "data"
        / "prepared_int"
        / f"orders_{args.orders}_seed_{args.seed}"
    )

    output_path = (
        ROOT
        / "config"
        / "hma_int"
        / f"metadata_{args.orders}_seed_{args.seed}.json"
    )

    if output_path.exists():

        raise FileExistsError(
            f"Metadata already exists: {output_path}"
        )

    print("=" * 60)
    print("HMA INTEGER METADATA")
    print("=" * 60)

    print(f"SDV version: {sdv.__version__}")
    print(f"Input: {input_dir}")

    data = load_data(input_dir)

    data = prepare_hma_data(data)

    print("\nIdentifier data types:")

    for table, columns in INTEGER_IDENTIFIER_COLUMNS.items():

        for column in columns:

            print(
                f"  {table}.{column}: "
                f"{data[table][column].dtype}"
            )

    print("\nCreating metadata...")

    metadata = create_metadata(data)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata.save_to_json(
        filepath=str(output_path)
    )

    print(f"\nMetadata saved to: {output_path}")

    print("\nTraining tables:")

    for table, df in data.items():

        print(
            f"  {table}: "
            f"{len(df)} rows, "
            f"{len(df.columns)} columns"
        )

    print("\nMetadata validation successful.")


if __name__ == "__main__":
    main()
