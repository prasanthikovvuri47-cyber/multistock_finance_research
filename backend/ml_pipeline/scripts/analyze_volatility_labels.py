import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]

SPLIT_DIR = BASE / "data" / "processed" / "splits"

MULTIPLIERS = [0.5, 0.75, 1.0]
HORIZONS = [5, 10, 20]

def create_labels(df, horizon, multiplier):

    annual_volatility = df["Historical_Volatility"]

    threshold = (
        multiplier
        * annual_volatility
        * np.sqrt(horizon / 252)
    )

    labels = np.where(
        df["Future_Return"] > threshold,
        "Upward",
        np.where(
            df["Future_Return"] < -threshold,
            "Downward",
            "Sideways"
        )
    )

    return pd.Series(labels, index=df.index)


for horizon in HORIZONS:

    print("\n" + "=" * 65)
    print(f"{horizon}-DAY VOLATILITY LABEL ANALYSIS")
    print("=" * 65)

    for split in ["train", "validation"]:

        path = SPLIT_DIR / f"{split}_{horizon}d.csv"
        df = pd.read_csv(path)

        print(f"\n{split.upper()}")

        for multiplier in MULTIPLIERS:

            labels = create_labels(
                df,
                horizon,
                multiplier
            )

            distribution = (
                labels.value_counts(normalize=True)
                .reindex(
                    ["Downward", "Sideways", "Upward"],
                    fill_value=0
                ) * 100
            )

            print(f"\nMultiplier: {multiplier}")

            for name, percentage in distribution.items():
                print(f"{name:10s}: {percentage:.2f}%")
