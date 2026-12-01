
import argparse
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(
        description="Create controlled RelSynth configuration"
    )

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
        "--generation-seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    config_dir = ROOT / "config" / "relsynth"

    source_path = (
        config_dir
        / f"spec_{args.orders}_seed_{args.seed}.yaml"
    )

    output_path = (
        config_dir
        / f"spec_controlled_{args.orders}_seed_{args.seed}.yaml"
    )

    if not source_path.exists():
        raise FileNotFoundError(source_path)

    if output_path.exists():
        raise FileExistsError(output_path)

    with source_path.open(
        "r",
        encoding="utf-8",
    ) as file:
        spec = yaml.safe_load(file)

    entities = spec["entities"]

    # -------------------------------------------------
    # 1. Experiment name
    # -------------------------------------------------

    spec["name"] = (
        f"olist_{args.orders}_controlled"
    )

    # -------------------------------------------------
    # 2. Source configuration
    # -------------------------------------------------

    spec["source"] = {
        "kind": "parquet",
        "path": (
            "../../data/prepared/"
            f"orders_{args.orders}_seed_{args.seed}"
        ),
    }

    # -------------------------------------------------
    # 3. Target configuration
    # -------------------------------------------------

    spec["target"] = {
        "kind": "parquet",
        "path": (
            "../../results/relsynth/"
            f"orders_{args.orders}_seed_{args.seed}/"
            "pilot_001/raw"
        ),
    }

    # -------------------------------------------------
    # 4. Composite unique keys
    # -------------------------------------------------
    # RelSynth does not support composite primary keys
    # in the installed release.
    #
    # Composite unique keys are used instead.
    # Their uniqueness and null values must be
    # independently validated after generation.

    entities["order_items"]["keys"] = [
        {
            "attributes": [
                "order_id",
                "order_item_id",
            ],
            "primary": False,
        }
    ]

    entities["order_payments"]["keys"] = [
        {
            "attributes": [
                "order_id",
                "payment_sequential",
            ],
            "primary": False,
        }
    ]

    # -------------------------------------------------
    # 5. Customer attribute classification
    # -------------------------------------------------

    customer_attributes = (
        entities["customers"]["attributes"]
    )

    for column in [
        "customer_unique_id",
        "customer_zip_code_prefix",
        "customer_city",
    ]:
        customer_attributes[column] = {
            "kind": "categorical"
        }

    # -------------------------------------------------
    # 6. Datetime consistency
    # -------------------------------------------------

    entities["orders"]["attributes"][
        "order_estimated_delivery_date"
    ] = {
        "kind": "datetime"
    }

    # -------------------------------------------------
    # 7. Disable inferred business rules
    # -------------------------------------------------

    inferred_rules = spec.get("rules", [])

    rules_path = (
        config_dir
        / f"inferred_rules_{args.orders}_seed_{args.seed}.yaml"
    )

    # Preserve the automatically inferred rules
    # for later experiments.

    if not rules_path.exists():
        with rules_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            yaml.safe_dump(
                {"rules": inferred_rules},
                file,
                sort_keys=False,
                allow_unicode=True,
            )

    spec["rules"] = []

    # -------------------------------------------------
    # 8. Synthesis configuration
    # -------------------------------------------------

    spec.setdefault("synthesis", {})

    spec["synthesis"]["seed"] = (
        args.generation_seed
    )

    spec["synthesis"]["scale"] = {
        "default": 1.0
    }

    # Remove outdated automatic review messages.
    # They remain in the original specification.

    spec.pop("review", None)

    # -------------------------------------------------
    # 9. Save controlled specification
    # -------------------------------------------------

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        yaml.safe_dump(
            spec,
            file,
            sort_keys=False,
            allow_unicode=True,
        )

    # -------------------------------------------------
    # 10. Print configuration summary
    # -------------------------------------------------

    print("=" * 60)
    print("RELSYNTH CONTROLLED CONFIGURATION")
    print("=" * 60)

    print(f"Tables: {len(entities)}")

    print(
        f"Relationships: "
        f"{len(spec['relationships'])}"
    )

    print(
        f"Disabled inferred rules: "
        f"{len(inferred_rules)}"
    )

    print("\nPrimary keys:")

    primary_key_count = 0

    for table, entity in entities.items():
        for key in entity.get("keys", []):
            if key.get("primary", False):
                print(
                    f"  {table}: "
                    f"{key['attributes']}"
                )

                primary_key_count += 1

    print("\nUnique keys:")

    unique_key_count = 0

    for table, entity in entities.items():
        for key in entity.get("keys", []):
            if not key.get("primary", False):
                print(
                    f"  {table}: "
                    f"{key['attributes']}"
                )

                unique_key_count += 1

    print(f"\nPrimary key definitions: {primary_key_count}")
    print(f"Unique key definitions: {unique_key_count}")

    print(
        f"\nGeneration seed: "
        f"{args.generation_seed}"
    )

    print("Scale: 1.0")

    print("\nSource:")
    print(f"  {spec['source']['path']}")

    print("\nTarget:")
    print(f"  {spec['target']['path']}")

    print(f"\nConfiguration: {output_path}")
    print(f"Inferred rules: {rules_path}")

    print(
        "\nConfiguration created successfully."
    )


if __name__ == "__main__":
    main()
