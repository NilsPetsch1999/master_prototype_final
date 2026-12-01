
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

REFERENCE_DIR = (
    ROOT
    / "data"
    / "prepared"
    / "orders_1000_seed_42"
)

SYNTHETIC_DIR = (
    ROOT
    / "results"
    / "hma_legacy"
    / "orders_1000_seed_42"
    / "1795485795083538000"
    / "restored"
)

TABLES = {
    "order_items": "order_item_id",
    "order_payments": "payment_sequential",
}


def analyze_sequences(df, sequence_column):
    keys = ["order_id", sequence_column]

    duplicates = df.duplicated(
        subset=keys,
        keep=False,
    )

    groups = df.groupby("order_id")

    invalid_sequences = 0

    for order_id, group in groups:
        actual = sorted(
            group[sequence_column].tolist()
        )

        expected = list(
            range(1, len(group) + 1)
        )

        if actual != expected:
            invalid_sequences += 1

    print(f"Rows: {len(df)}")
    print(f"Distinct orders: {df['order_id'].nunique()}")

    print(
        "Excess duplicate keys:",
        df.duplicated(subset=keys).sum(),
    )

    print(
        "Rows involved in duplicate keys:",
        duplicates.sum(),
    )

    print(
        "Orders with invalid sequences:",
        invalid_sequences,
    )

    print("\nSequence value distribution:")

    print(
        df[sequence_column]
        .value_counts(dropna=False)
        .sort_index()
        .to_string()
    )

    print("\nRows per order:")

    print(
        groups.size()
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nDuplicate key examples:")

    print(
        df.loc[duplicates, keys]
        .sort_values(keys)
        .head(30)
        .to_string(index=False)
    )


def main():
    for table, sequence_column in TABLES.items():
        print("\n" + "=" * 60)
        print(f"TABLE: {table}")
        print("=" * 60)

        reference = pd.read_parquet(
            REFERENCE_DIR / f"{table}.parquet"
        )

        synthetic = pd.read_parquet(
            SYNTHETIC_DIR / f"{table}.parquet"
        )

        print("\nREFERENCE DATA")
        print("-" * 60)

        analyze_sequences(
            reference,
            sequence_column,
        )

        print("\nSYNTHETIC DATA")
        print("-" * 60)

        analyze_sequences(
            synthetic,
            sequence_column,
        )


if __name__ == "__main__":
    main()
