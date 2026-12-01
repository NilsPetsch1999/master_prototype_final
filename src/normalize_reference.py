
import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL


ROOT = Path(__file__).resolve().parents[1]

SOURCE_DATABASE = "olist_reference"
TARGET_DATABASE = "olist_reference_int"

MAPPING_DIR = ROOT / "data" / "mappings"
RESULT_DIR = ROOT / "results" / "reference_int"

TABLES = [
    "customers",
    "products",
    "orders",
    "order_items",
    "order_payments",
]

PRIMARY_KEYS = {
    "customers": ["customer_id"],
    "products": ["product_id"],
    "orders": ["order_id"],
    "order_items": ["order_id", "order_item_id"],
    "order_payments": [
        "order_id",
        "payment_sequential",
    ],
}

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

RELATIONSHIPS = [
    ("orders", "customer_id", "customers"),
    ("order_items", "order_id", "orders"),
    ("order_items", "product_id", "products"),
    ("order_payments", "order_id", "orders"),
]

UINT32_MAX = 4294967295


def create_db_engine(database):

    load_dotenv(ROOT / ".env")

    password = os.environ["MYSQL_ROOT_PASSWORD"]

    url = URL.create(
        drivername="mysql+pymysql",
        username="root",
        password=password,
        host="127.0.0.1",
        port=int(os.getenv("MYSQL_PORT", "3308")),
        database=database,
        query={"charset": "utf8mb4"},
    )

    return create_engine(
        url,
        pool_pre_ping=True,
    )


def load_reference_data(engine):

    data = {}

    with engine.connect() as connection:

        for table in TABLES:

            print(f"Loading {table} ...")

            frame = pd.read_sql_table(
                table,
                connection,
                coerce_float=False,
            )

            frame = frame.sort_values(
                PRIMARY_KEYS[table],
                kind="stable",
            ).reset_index(drop=True)

            data[table] = frame

            print(f"  Rows: {len(frame):,}")

    return data


def validate_integrity(data):

    report = {
        "tables": {},
        "relationships": {},
        "integrity_valid": True,
    }

    for table, keys in PRIMARY_KEYS.items():

        frame = data[table]

        duplicates = int(
            frame.duplicated(subset=keys).sum()
        )

        null_keys = int(
            frame[keys].isna().any(axis=1).sum()
        )

        report["tables"][table] = {
            "rows": len(frame),
            "duplicate_keys": duplicates,
            "null_keys": null_keys,
        }

        if duplicates or null_keys:
            report["integrity_valid"] = False

    for child, column, parent in RELATIONSHIPS:

        parent_key = PRIMARY_KEYS[parent][0]

        valid = (
            data[child][column].notna()
            & data[child][column].isin(
                data[parent][parent_key]
            )
        )

        invalid = int((~valid).sum())

        name = (
            f"{child}.{column}"
            f" -> {parent}.{parent_key}"
        )

        report["relationships"][name] = {
            "rows": len(data[child]),
            "invalid_foreign_keys": invalid,
            "valid_foreign_key_rate": (
                float(valid.mean())
                if len(valid) else None
            ),
        }

        if invalid:
            report["integrity_valid"] = False

    report["total_rows"] = sum(
        len(frame)
        for frame in data.values()
    )

    return report


def create_identifier_mappings(data):

    mappings = {}

    for group, columns in IDENTIFIER_GROUPS.items():

        values = set()

        for table, column in columns:

            series = data[table][column].dropna()

            if not series.map(
                lambda value: isinstance(value, str)
            ).all():

                raise TypeError(
                    f"Expected string identifiers: "
                    f"{table}.{column}"
                )

            values.update(series.tolist())

        sorted_values = sorted(values)

        if len(sorted_values) > UINT32_MAX:

            raise OverflowError(
                f"Too many identifiers: {group}"
            )

        mapping = {
            original_id: integer_id
            for integer_id, original_id in enumerate(
                sorted_values,
                start=1,
            )
        }

        mappings[group] = mapping

        print(
            f"Mapping {group}: "
            f"{len(mapping):,} identifiers"
        )

    return mappings


def transform_data(data, mappings):

    transformed = {
        table: frame.copy(deep=True)
        for table, frame in data.items()
    }

    report = {}

    for group, columns in IDENTIFIER_GROUPS.items():

        mapping = mappings[group]

        for table, column in columns:

            before = data[table][column]

            after = before.map(mapping).astype(
                "UInt32"
            )

            if not before.isna().equals(after.isna()):

                raise ValueError(
                    f"NULL pattern changed: "
                    f"{table}.{column}"
                )

            if before.nunique() != after.nunique():

                raise ValueError(
                    f"Distinct count changed: "
                    f"{table}.{column}"
                )

            transformed[table][column] = after

            report[f"{table}.{column}"] = {
                "rows": len(before),
                "distinct_before": int(
                    before.nunique()
                ),
                "distinct_after": int(
                    after.nunique()
                ),
                "minimum_integer_id": (
                    int(after.min())
                    if after.notna().any() else None
                ),
                "maximum_integer_id": (
                    int(after.max())
                    if after.notna().any() else None
                ),
                "null_values": int(
                    after.isna().sum()
                ),
            }

    return transformed, report


def validate_transformation(
    original,
    transformed,
    mappings,
):

    changed_columns = {
        table: set()
        for table in TABLES
    }

    for group, columns in IDENTIFIER_GROUPS.items():

        mapping = mappings[group]

        reverse_mapping = {
            integer_id: original_id
            for original_id, integer_id
            in mapping.items()
        }

        if len(mapping) != len(reverse_mapping):

            raise ValueError(
                f"Mapping is not bijective: {group}"
            )

        for table, column in columns:

            changed_columns[table].add(column)

            restored = transformed[table][column].map(
                reverse_mapping
            )

            original_values = (
                original[table][column]
                .astype("string")
            )

            restored_values = restored.astype("string")

            pd.testing.assert_series_equal(
                original_values,
                restored_values,
                check_names=False,
            )

    for table in TABLES:

        if len(original[table]) != len(
            transformed[table]
        ):

            raise ValueError(
                f"Row count changed: {table}"
            )

        if list(original[table].columns) != list(
            transformed[table].columns
        ):

            raise ValueError(
                f"Column structure changed: {table}"
            )

        unchanged_columns = [
            column
            for column in original[table].columns
            if column not in changed_columns[table]
        ]

        pd.testing.assert_frame_equal(
            original[table][unchanged_columns],
            transformed[table][unchanged_columns],
        )

    return True


def save_mappings(mappings):

    MAPPING_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for group, mapping in mappings.items():

        path = MAPPING_DIR / f"{group}.parquet"

        frame = pd.DataFrame({
            "original_id": list(mapping.keys()),
            "integer_id": pd.array(
                list(mapping.values()),
                dtype="UInt32",
            ),
        })

        if path.exists():

            existing = pd.read_parquet(path)

            pd.testing.assert_frame_equal(
                existing,
                frame,
            )

            print(f"Existing mapping verified: {path}")

        else:

            frame.to_parquet(
                path,
                index=False,
            )

            print(f"Mapping saved: {path}")


def verify_target_schema(connection):

    rows = connection.execute(
        text("""
            SELECT
                TABLE_NAME,
                COLUMN_NAME,
                COLUMN_TYPE
            FROM information_schema.COLUMNS
            WHERE TABLE_SCHEMA = :database
        """),
        {"database": TARGET_DATABASE},
    ).fetchall()

    column_types = {
        (row[0], row[1]): row[2]
        for row in rows
    }

    for columns in IDENTIFIER_GROUPS.values():

        for table, column in columns:

            actual = column_types.get(
                (table, column)
            )

            if actual != "int unsigned":

                raise ValueError(
                    f"Unexpected target type: "
                    f"{table}.{column}: {actual}"
                )

    engines = connection.execute(
        text("""
            SELECT TABLE_NAME, ENGINE
            FROM information_schema.TABLES
            WHERE TABLE_SCHEMA = :database
        """),
        {"database": TARGET_DATABASE},
    ).fetchall()

    table_engines = dict(engines)

    for table in TABLES:

        if table_engines.get(table) != "InnoDB":

            raise ValueError(
                f"Expected InnoDB table: {table}"
            )


def verify_target_empty(connection):

    for table in TABLES:

        count = connection.execute(
            text(
                f"SELECT COUNT(*) FROM `{table}`"
            )
        ).scalar_one()

        if count != 0:

            raise ValueError(
                f"Target table is not empty: "
                f"{table} ({count} rows)"
            )


def import_data(engine, data):

    counts = {}

    # All inserts use the same transaction.
    # Any exception causes a rollback.

    with engine.begin() as connection:

        verify_target_schema(connection)
        verify_target_empty(connection)

        connection.execute(
            text("SET SESSION FOREIGN_KEY_CHECKS = 1")
        )

        connection.execute(
            text("""
                SET SESSION sql_mode =
                CONCAT_WS(
                    ',',
                    NULLIF(@@SESSION.sql_mode, ''),
                    'STRICT_ALL_TABLES'
                )
            """)
        )

        for table in TABLES:

            print(f"Importing {table} ...")

            data[table].to_sql(
                name=table,
                con=connection,
                if_exists="append",
                index=False,
                chunksize=1000,
                method="multi",
            )

            count = connection.execute(
                text(
                    f"SELECT COUNT(*) FROM `{table}`"
                )
            ).scalar_one()

            if count != len(data[table]):

                raise ValueError(
                    f"Import row count mismatch: "
                    f"{table}"
                )

            counts[table] = int(count)

            print(f"  Imported: {count:,}")

    return counts


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Transform and validate without DB import.",
    )

    args = parser.parse_args()

    start = time.perf_counter()

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    run_id = str(time.time_ns())

    report = {
        "run_id": run_id,
        "source_database": SOURCE_DATABASE,
        "target_database": TARGET_DATABASE,
        "check_only": args.check_only,
        "mapping_strategy": (
            "Sorted distinct original identifiers "
            "mapped to ascending integers starting at 1"
        ),
        "started_at": datetime.now().isoformat(),
        "timings_seconds": {},
    }

    report_path = (
        RESULT_DIR
        / f"normalization_{run_id}.json"
    )

    source_engine = create_db_engine(
        SOURCE_DATABASE
    )

    target_engine = create_db_engine(
        TARGET_DATABASE
    )

    try:

        stage_start = time.perf_counter()

        original = load_reference_data(
            source_engine
        )

        report["timings_seconds"]["data_loading"] = (
            time.perf_counter() - stage_start
        )

        stage_start = time.perf_counter()

        report["integrity_before"] = (
            validate_integrity(original)
        )

        if not report["integrity_before"][
            "integrity_valid"
        ]:

            raise ValueError(
                "Original reference integrity failed."
            )

        report["timings_seconds"]["validation_before"] = (
            time.perf_counter() - stage_start
        )

        stage_start = time.perf_counter()

        mappings = create_identifier_mappings(
            original
        )

        report["mapping_sizes"] = {
            group: len(mapping)
            for group, mapping in mappings.items()
        }

        report["timings_seconds"]["mapping_creation"] = (
            time.perf_counter() - stage_start
        )

        stage_start = time.perf_counter()

        transformed, column_report = transform_data(
            original,
            mappings,
        )

        report["identifier_columns"] = column_report

        report["timings_seconds"]["transformation"] = (
            time.perf_counter() - stage_start
        )

        stage_start = time.perf_counter()

        report["transformation_valid"] = (
            validate_transformation(
                original,
                transformed,
                mappings,
            )
        )

        report["integrity_after"] = (
            validate_integrity(transformed)
        )

        if (
            report["integrity_before"]
            != report["integrity_after"]
        ):

            raise ValueError(
                "Integrity statistics changed."
            )

        report["non_identifier_attributes_unchanged"] = (
            True
        )

        report["bijective_mapping_verified"] = True

        report["timings_seconds"]["validation_after"] = (
            time.perf_counter() - stage_start
        )

        with target_engine.connect() as connection:

            verify_target_schema(connection)
            verify_target_empty(connection)

        if args.check_only:

            print(
                "\nCheck-only mode: "
                "No mappings or database rows written."
            )

            report["status"] = "validated"

        else:

            stage_start = time.perf_counter()

            save_mappings(mappings)

            report["timings_seconds"]["mapping_saving"] = (
                time.perf_counter() - stage_start
            )

            stage_start = time.perf_counter()

            report["imported_rows"] = import_data(
                target_engine,
                transformed,
            )

            report["timings_seconds"]["database_import"] = (
                time.perf_counter() - stage_start
            )

            report["status"] = "completed"

    except Exception as error:

        report["status"] = "failed"
        report["error"] = str(error)

        raise

    finally:

        report["finished_at"] = (
            datetime.now().isoformat()
        )

        report["timings_seconds"]["total"] = (
            time.perf_counter() - start
        )

        with report_path.open(
            "w",
            encoding="utf-8",
        ) as file:

            json.dump(
                report,
                file,
                indent=2,
                ensure_ascii=False,
            )

        print("\n" + "=" * 60)
        print("REFERENCE NORMALIZATION REPORT")
        print("=" * 60)

        print(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
            )
        )

        print(f"\nReport saved: {report_path}")

        source_engine.dispose()
        target_engine.dispose()


if __name__ == "__main__":
    main()
