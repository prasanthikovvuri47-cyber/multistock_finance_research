
import json
import numpy as np
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

BASE = Path(__file__).resolve().parents[1]

SOURCE = BASE / "data" / "processed" / "volatility_experiment"

OUTPUT = (
    BASE / "data" / "processed" /
    "market_relative_experiment"
)

REPORT_DIR = BASE / "data" / "reports"

BANK_FILE = BASE / "data" / "raw" / "market" / "NSEBANK.csv"

OUTPUT.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [5, 10, 20]
SPLITS = ["train", "validation", "test"]


# --------------------------------------------------
# LOAD BANK NIFTY DATA
# --------------------------------------------------

print("Loading BANK NIFTY historical data...")

bank = pd.read_csv(
    BANK_FILE,
    parse_dates=["Date"]
)

bank = bank.sort_values("Date")
bank = bank.drop_duplicates(subset=["Date"])

# Calculate historical 20-trading-session return.
bank["BANKNIFTY_Return_20D"] = (
    bank["Close"].pct_change(periods=20)
)

bank_returns = bank.set_index("Date")[
    "BANKNIFTY_Return_20D"
]

print("BANK NIFTY rows:", len(bank))
print("BANK NIFTY date range:",
      bank.index.min(), "to", bank.index.max())


# --------------------------------------------------
# PROCESS EACH HORIZON
# --------------------------------------------------

reports = []

for horizon in HORIZONS:

    print("\n" + "=" * 60)
    print(f"PROCESSING {horizon}-DAY DATASET")
    print("=" * 60)

    train_path = SOURCE / f"train_{horizon}d.csv"

    train = pd.read_csv(
        train_path,
        parse_dates=["Date"]
    )

    # Calculate thresholds using training data only.
    volatility_median = train[
        "Historical_Volatility"
    ].median()

    volatility_75 = train[
        "Historical_Volatility"
    ].quantile(0.75)

    horizon_report = {
        "horizon": horizon,
        "splits": {},
        "volatility_median": float(volatility_median),
        "volatility_75_percentile": float(volatility_75),
    }

    # --------------------------------------------------
    # PROCESS TRAIN, VALIDATION AND TEST
    # --------------------------------------------------

    for split in SPLITS:

        print(f"\nProcessing {split}...")

        input_file = (
            SOURCE / f"{split}_{horizon}d.csv"
        )

        df = pd.read_csv(
            input_file,
            parse_dates=["Date"]
        )

        original_rows = len(df)

        # --------------------------------------------------
        # ADD BANK NIFTY 20-DAY RETURN
        # --------------------------------------------------

        df["BANKNIFTY_Return_20D"] = (
            df["Date"].map(bank_returns)
        )

        missing_count = int(
            df["BANKNIFTY_Return_20D"].isna().sum()
        )

        if missing_count:
            missing_dates = (
                df.loc[
                    df["BANKNIFTY_Return_20D"].isna(),
                    "Date"
                ]
                .drop_duplicates()
                .dt.strftime("%Y-%m-%d")
                .tolist()
            )

            print(
                "Missing BANK NIFTY dates:",
                missing_dates[:10]
            )

            # Remove only rows where the benchmark return
            # cannot be calculated.
            df = df.dropna(
                subset=["BANKNIFTY_Return_20D"]
            ).copy()

        # --------------------------------------------------
        # RELATIVE STRENGTH FEATURES
        # --------------------------------------------------

        df["NIFTY_RS_5D"] = (
            df["Return_5D"] -
            df["NIFTY_Return_5D"]
        )

        df["NIFTY_RS_20D"] = (
            df["Return_20D"] -
            df["NIFTY_Return_20D"]
        )

        df["BANKNIFTY_RS_5D"] = (
            df["Return_5D"] -
            df["BANKNIFTY_Return_5D"]
        )

        df["BANKNIFTY_RS_20D"] = (
            df["Return_20D"] -
            df["BANKNIFTY_Return_20D"]
        )

        # --------------------------------------------------
        # MARKET TREND FEATURES
        # --------------------------------------------------

        df["NIFTY_TREND"] = (
            df["NIFTY_Return_20D"] > 0
        ).astype(int)

        df["BANKNIFTY_TREND"] = (
            df["BANKNIFTY_Return_20D"] > 0
        ).astype(int)

        # --------------------------------------------------
        # VOLATILITY REGIME FEATURES
        # --------------------------------------------------

        df["HIGH_VOLATILITY"] = (
            df["Historical_Volatility"] >
            volatility_75
        ).astype(int)

        df["LOW_VOLATILITY"] = (
            df["Historical_Volatility"] <
            volatility_median
        ).astype(int)

        # --------------------------------------------------
        # VALIDATE FEATURES
        # --------------------------------------------------

        new_features = [
            "BANKNIFTY_Return_20D",
            "NIFTY_RS_5D",
            "NIFTY_RS_20D",
            "BANKNIFTY_RS_5D",
            "BANKNIFTY_RS_20D",
            "NIFTY_TREND",
            "BANKNIFTY_TREND",
            "HIGH_VOLATILITY",
            "LOW_VOLATILITY",
        ]

        if df[new_features].isna().any().any():
            raise ValueError(
                f"Missing values found in new features: {split}"
            )

        if not np.isfinite(
            df[new_features].to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"Infinite values found in {split}"
            )

        # --------------------------------------------------
        # SAVE EXPERIMENTAL DATASET
        # --------------------------------------------------

        output_file = (
            OUTPUT / f"{split}_{horizon}d.csv"
        )

        df.to_csv(
            output_file,
            index=False
        )

        horizon_report["splits"][split] = {
            "original_rows": original_rows,
            "output_rows": len(df),
            "removed_rows": original_rows - len(df),
            "features_added": new_features,
            "output_file": str(output_file),
        }

        print("Original rows:", original_rows)
        print("Output rows:", len(df))
        print("New features:", len(new_features))

    reports.append(horizon_report)


# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

report_path = (
    REPORT_DIR /
    "market_relative_features_report.json"
)

with open(report_path, "w") as file:
    json.dump(
        reports,
        file,
        indent=4
    )


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 60)
print("MARKET RELATIVE FEATURE ENGINEERING COMPLETED")
print("=" * 60)

print("New features added:")

for feature in [
    "BANKNIFTY_Return_20D",
    "NIFTY_RS_5D",
    "NIFTY_RS_20D",
    "BANKNIFTY_RS_5D",
    "BANKNIFTY_RS_20D",
    "NIFTY_TREND",
    "BANKNIFTY_TREND",
    "HIGH_VOLATILITY",
    "LOW_VOLATILITY",
]:
    print("-", feature)

print("\nOutput directory:", OUTPUT)
print("Report:", report_path)
