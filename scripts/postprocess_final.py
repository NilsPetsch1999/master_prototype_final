import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--orders",
    type=int,
    nargs="+",
    default=[1000, 10000, 50000, 99441],
)

args = parser.parse_args()

manifest = json.loads(
    (ROOT / "config/evaluation/final_experiments.json").read_text()
)

for orders in args.orders:

    command = [
        sys.executable,
        "-u",
        str(ROOT / "src/postprocess_data.py"),
        "--orders", str(orders),
        "--seed", str(manifest["reference_seed"]),
        "--evaluate",
    ]

    included = []
    skipped = []

    for method, directory in manifest["experiments"][str(orders)].items():

        if method == "reference":
            continue

        if directory is None:
            skipped.append(method)
            continue

        command.extend([
            "--candidate",
            method,
            str(ROOT / directory),
        ])

        included.append(method)

    if not included:
        raise RuntimeError(f"No candidates for {orders}")

    print("=" * 70, flush=True)
    print("POSTPROCESSING:", orders, flush=True)
    print("Included:", included, flush=True)
    print("Skipped:", skipped, flush=True)
    print("Command:", command, flush=True)
    print("=" * 70, flush=True)

    started = time.perf_counter()

    subprocess.run(
        command,
        cwd=ROOT,
        check=True,
    )

    elapsed = time.perf_counter() - started

    print(
        f"COMPLETED: {orders} | {elapsed:.2f} seconds",
        flush=True,
    )
