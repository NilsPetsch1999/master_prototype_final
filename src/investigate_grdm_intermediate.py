import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import ks_2samp
from zipfile import ZipFile, ZIP_DEFLATED

base = Path(
    "external/GRDM/rdbdiff_workspace/"
    "olist_int_orders_1000_seed_42/"
    "pilot_1000_v1/seed_42"
)

training = Path(
    "config/grdm_int/orders_1000_seed_42/training_data"
)

output = Path("results/grdm_int/intermediate_investigation")
output.mkdir(parents=True, exist_ok=True)

generated_path = (
    base
    / "synthetic_data_sampled_structure_size_multiplier_1.0"
    / "node_type_to_X_syn.pkl"
)

with generated_path.open("rb") as f:
    generated = pickle.load(f)

summary = []

for table, generated_values in generated.items():

    print(f"\n=== {table.upper()} ===")

    with (
        base / "normalizers" / f"{table}_normalizer.pkl"
    ).open("rb") as f:
        normalizer = pickle.load(f)

    df = pd.read_csv(training / f"{table}.csv")

    columns = [
        col for col in df.columns
        if not col.endswith("_id")
    ]

    original = df[columns].to_numpy(dtype=np.float64)

    assert original.shape[1] == normalizer.n_features_in_
    assert generated_values.shape[1] == len(columns)

    assert np.isfinite(original).all()
    assert np.isfinite(generated_values).all()

    normalized = normalizer.transform(original)

    inverse = normalizer.inverse_transform(
        generated_values.copy()
    )

    roundtrip = normalizer.inverse_transform(
        normalized.copy()
    )

    matrices = {
        "training_encoded": original,
        "training_normalized": normalized,
        "generated_normalized": generated_values,
        "generated_inverse": inverse,
        "training_roundtrip": roundtrip
    }

    for label, matrix in matrices.items():
        pd.DataFrame(
            matrix, columns=columns
        ).to_csv(
            output / f"{table}_{label}.csv",
            index=False
        )

    pd.DataFrame(
        normalizer.quantiles_,
        columns=columns
    ).to_csv(
        output / f"{table}_quantiles.csv",
        index=False
    )

    for i, col in enumerate(columns):

        ref = normalized[:, i]
        gen = generated_values[:, i]

        ref_min = float(ref.min())
        ref_max = float(ref.max())

        row = {
            "table": table,
            "attribute": col,
            "training_rows": len(ref),
            "generated_rows": len(gen),
            "training_min": ref_min,
            "training_max": ref_max,
            "training_mean": float(ref.mean()),
            "training_std": float(ref.std()),
            "generated_min": float(gen.min()),
            "generated_max": float(gen.max()),
            "generated_mean": float(gen.mean()),
            "generated_std": float(gen.std()),
            "normalized_ks": float(
                ks_2samp(ref, gen).statistic
            ),
            "inverse_ks": float(
                ks_2samp(
                    original[:, i],
                    inverse[:, i]
                ).statistic
            ),
            "below_training_range": int(
                (gen < ref_min - 1e-6).sum()
            ),
            "above_training_range": int(
                (gen > ref_max + 1e-6).sum()
            ),
            "roundtrip_max_error": float(
                np.max(
                    np.abs(
                        original[:, i] - roundtrip[:, i]
                    )
                )
            )
        }

        summary.append(row)

        print(
            f"{col:40s} "
            f"KS normalized: {row['normalized_ks']:.4f} "
            f"KS inverse: {row['inverse_ks']:.4f}"
        )

pd.DataFrame(summary).to_csv(
    output / "summary.csv",
    index=False
)

print("\n=== LARGEST NORMALIZED DISTRIBUTION DEVIATIONS ===")

print(
    pd.DataFrame(summary)
    .sort_values("normalized_ks", ascending=False)
    [["table", "attribute", "normalized_ks", "inverse_ks"]]
    .head(15)
    .to_string(index=False)
)

with ZipFile(
    "grdm_intermediate_investigation.zip",
    "w",
    ZIP_DEFLATED
) as z:
    for file in output.glob("*.csv"):
        z.write(file, file.name)

print("\nCreated grdm_intermediate_investigation.zip")
