import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MANIFEST = ROOT / "config/evaluation/final_experiments.json"

TABLES = [
    "customers",
    "orders",
    "products",
    "order_items",
    "order_payments",
]

parser = argparse.ArgumentParser()
parser.add_argument(
    "--orders",
    type=int,
    nargs="+",
    default=[1000, 10000, 50000, 99441],
)
args = parser.parse_args()

manifest = json.loads(MANIFEST.read_text())
seed = manifest["reference_seed"]

for orders in args.orders:

    methods = manifest["experiments"][str(orders)]

    command = [
        sys.executable,
        str(ROOT / "src/evaluate_data.py"),
        "--orders", str(orders),
        "--seed", str(seed),
    ]

    included = []
    skipped = []

    for method, directory in methods.items():

        if method == "reference":
            continue

        if directory is None:
            skipped.append(method)
            continue

        path = ROOT / directory

        for table in TABLES:
            if not (path / f"{table}.parquet").is_file():
                raise FileNotFoundError(
                    path / f"{table}.parquet"
                )

        command.extend([
            "--candidate", method, str(path)
        ])

        included.append(method)

    if not included:
        raise RuntimeError("No candidates available")

    print("=" * 70, flush=True)
    print("EVALUATION:", orders, flush=True)
    print("Included:", included, flush=True)
    print("Skipped:", skipped, flush=True)
    print("Command:", command, flush=True)
    print("=" * 70, flush=True)

    started = time.perf_counter()

    subprocess.run(command, cwd=ROOT, check=True)

    elapsed = time.perf_counter() - started

    print(
        f"COMPLETED: {orders} | {elapsed:.2f} seconds",
        flush=True,
    )
