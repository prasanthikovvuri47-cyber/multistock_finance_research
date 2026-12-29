
import numpy as np
import pandas as pd
from pathlib import Path
import json

BASE = Path(__file__).resolve().parents[1]

SOURCE = BASE / "data" / "processed" / "splits"

OUTPUT = (
    BASE / "data" / "processed" /
    "binary_direction_experiment"
)

REPORT_DIR = BASE / "data" / "reports"

OUTPUT.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [5, 10, 20]
SPLITS = ["train", "validation", "test"]

MULTIPLIER = 0.5

report = []

for horizon in HORIZONS:

    print("\n" + "=" * 65)
    print(f"BUILDING {horizon}-DAY BINARY DATA")
    print("=" * 65)

    horizon_report = {
        "horizon": horizon,
        "multiplier": MULTIPLIER,
        "splits": {},
    }

    for split in SPLITS:

        input_file = (
            SOURCE / f"{split}_{horizon}d.csv"
        )

        df = pd.read_csv(
            input_file,
            parse_dates=["Date"],
        )

        required_columns = [
            "Date",
            "Symbol",
            "Historical_Volatility",
            "Future_Return",
        ]

        missing = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns in {input_file}: {missing}"
            )

        if df[required_columns].isna().any().any():
            raise ValueError(
                f"Missing required values in {split}"
            )

        # Dynamic threshold using information available
        # at the prediction date.
        threshold = (
            MULTIPLIER
            * df["Historical_Volatility"]
            * np.sqrt(horizon / 252)
        )

        # Create binary labels.
        df["Target"] = np.where(
            df["Future_Return"] > threshold,
            "Upward",
            np.where(
                df["Future_Return"] < -threshold,
                "Downward",
                "Sideways",
            ),
        )

        # Exclude neutral observations from binary training.
        binary_df = df[
            df["Target"].isin(["Upward", "Downward"])
        ].copy()

        binary_df["Target"] = (
            binary_df["Target"].astype(str)
        )

        binary_df = binary_df.sort_values(
            ["Date", "Symbol"]
        ).reset_index(drop=True)

        if binary_df.empty:
            raise ValueError(
                f"No binary observations in {split}"
            )

        if binary_df["Target"].nunique() != 2:
            raise ValueError(
                f"Both classes are not present in {split}"
            )

        # Save separate binary dataset.
        output_file = (
            OUTPUT / f"{split}_{horizon}d.csv"
        )

        binary_df.to_csv(
            output_file,
            index=False,
        )

        original_rows = len(df)
        binary_rows = len(binary_df)
        excluded_rows = original_rows - binary_rows

        distribution = (
            binary_df["Target"]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
            .to_dict()
        )

        horizon_report["splits"][split] = {
            "original_rows": original_rows,
            "binary_rows": binary_rows,
            "excluded_sideways_rows": excluded_rows,
            "class_distribution_percent": distribution,
            "output_file": str(output_file),
        }

        print(f"\n{split.upper()}")
        print("Original rows:", original_rows)
        print("Binary rows:", binary_rows)
        print("Excluded sideways rows:", excluded_rows)
        print("Class distribution:", distribution)

    report.append(horizon_report)


# Save report.
report_file = (
    REPORT_DIR /
    "binary_direction_dataset_report.json"
)

with open(report_file, "w") as file:
    json.dump(
        report,
        file,
        indent=4,
    )

print("\n" + "=" * 65)
print("BINARY DIRECTION DATASETS CREATED")
print("=" * 65)

print("Output:", OUTPUT)
print("Report:", report_file)
