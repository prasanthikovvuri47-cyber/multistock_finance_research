import numpy as np
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]

SOURCE = BASE / "data" / "processed" / "splits"
OUTPUT = BASE / "data" / "processed" / "volatility_experiment"

OUTPUT.mkdir(parents=True, exist_ok=True)

HORIZONS = [5, 10, 20]
MULTIPLIER = 0.5

for horizon in HORIZONS:

    for split in ["train", "validation", "test"]:

        input_file = SOURCE / f"{split}_{horizon}d.csv"

        df = pd.read_csv(input_file)

        volatility = df["Historical_Volatility"]

        threshold = (
            MULTIPLIER
            * volatility
            * np.sqrt(horizon / 252)
        )

        df["Target"] = np.where(
            df["Future_Return"] > threshold,
            "Upward",
            np.where(
                df["Future_Return"] < -threshold,
                "Downward",
                "Sideways"
            )
        )

        output_file = (
            OUTPUT / f"{split}_{horizon}d.csv"
        )

        df.to_csv(output_file, index=False)

        print(
            f"{split.upper()} {horizon}D:",
            len(df),
            "rows"
        )

        print(
            df["Target"].value_counts(normalize=True)
            .mul(100).round(2)
        )

print("\nVolatility experimental datasets created.")
