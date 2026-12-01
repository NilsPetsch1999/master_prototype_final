
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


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

    source_path = (
        ROOT
        / "config"
        / "hma"
        / f"metadata_{args.orders}_seed_{args.seed}.json"
    )

    output_path = (
        ROOT
        / "config"
        / "hma_legacy"
        / f"metadata_{args.orders}_seed_{args.seed}.json"
    )

    metadata = json.loads(
        source_path.read_text(encoding="utf-8")
    )

    # Alternative regex for order IDs
    order_regex = "ORD_[0-9]{12}"

    affected_tables = [
        "orders",
        "order_items",
        "order_payments",
    ]

    for table in affected_tables:
        column = metadata["tables"][table]["columns"]["order_id"]

        old_regex = column.get("regex_format")

        column["regex_format"] = order_regex

        print(
            f"{table}.order_id: "
            f"{old_regex} -> {order_regex}"
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print(f"\nMetadata saved to: {output_path}")
    print("Alternative metadata created successfully.")


if __name__ == "__main__":
    main()
