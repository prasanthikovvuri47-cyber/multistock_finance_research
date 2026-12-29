from pathlib import Path
import json

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    BASE_DIR
    / "ml_pipeline"
    / "data"
    / "processed"
    / "binary_direction_experiment"
)

REPORT_DIR = (
    BASE_DIR
    / "ml_pipeline"
    / "data"
    / "reports"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

FILES = {
    "train": DATA_DIR / "train_5d.csv",
    "validation": DATA_DIR / "validation_5d.csv",
    "test": DATA_DIR / "test_5d.csv",
}

TARGET_CANDIDATES = [
    "Target",
    "target",
    "Direction",
    "direction",
    "Label",
    "label",
]

RETURN_CANDIDATES = [
    "Future_Return",
    "future_return",
    "Future_Return_5D",
    "Forward_Return",
]

DATE_CANDIDATES = ["Date", "date"]
SYMBOL_CANDIDATES = ["Symbol", "Stock", "Ticker", "symbol"]


def find_column(df, candidates):
    for column in candidates:
        if column in df.columns:
            return column
    return None


def normalize_target(series):
    if pd.api.types.is_numeric_dtype(series):
        values = set(series.dropna().unique())

        if values.issubset({0, 1}):
            return series.map({0: "Down", 1: "Up"})

    mapping = {
        "Down": "Down",
        "Downward": "Down",
        "down": "Down",
        "downward": "Down",
        "Up": "Up",
        "Upward": "Up",
        "up": "Up",
        "upward": "Up",
    }

    return series.map(mapping)


def audit_file(name, path):
    print("\n" + "=" * 70)
    print(f"{name.upper()} DATASET AUDIT")
    print("=" * 70)

    if not path.exists():
        print("File not found:", path)
        return None

    df = pd.read_csv(path)

    print("\nShape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    target_col = find_column(df, TARGET_CANDIDATES)
    return_col = find_column(df, RETURN_CANDIDATES)
    date_col = find_column(df, DATE_CANDIDATES)
    symbol_col = find_column(df, SYMBOL_CANDIDATES)

    print("\nDetected columns:")
    print("Target:", target_col)
    print("Future return:", return_col)
    print("Date:", date_col)
    print("Symbol:", symbol_col)

    result = {
        "dataset": name,
        "rows": len(df),
        "columns": len(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }

    print("\nMissing values:")
    print(df.isna().sum()[df.isna().sum() > 0])

    print("\nDuplicate complete rows:", result["duplicate_rows"])

    if date_col:
        dates = pd.to_datetime(df[date_col], errors="coerce")

        print("\nDate range:")
        print("Start:", dates.min())
        print("End:", dates.max())
        print("Invalid dates:", int(dates.isna().sum()))

        result["start_date"] = str(dates.min())
        result["end_date"] = str(dates.max())

    if symbol_col and date_col:
        duplicate_keys = df.duplicated(
            subset=[symbol_col, date_col],
            keep=False,
        )

        print("\nDuplicate stock-date records:", int(duplicate_keys.sum()))

        result["duplicate_stock_dates"] = int(duplicate_keys.sum())

    if target_col:
        print("\nTarget distribution:")
        print(df[target_col].value_counts(dropna=False))

        normalized = normalize_target(df[target_col])

        print("\nNormalized target distribution:")
        print(normalized.value_counts(dropna=False))

        result["target_distribution"] = {
            str(k): int(v)
            for k, v in normalized.value_counts(dropna=False).items()
        }

    if return_col and target_col:
        print("\nChecking target against future returns...")

        returns = pd.to_numeric(
            df[return_col],
            errors="coerce",
        )

        normalized = normalize_target(df[target_col])

        valid = returns.notna() & normalized.notna()

        comparison = pd.DataFrame({
            "Future_Return": returns[valid],
            "Target": normalized[valid],
        })

        print("\nMean future return by target:")
        print(comparison.groupby("Target")["Future_Return"].agg(
            ["count", "mean", "median", "min", "max"]
        ))

        print("\nTarget versus return sign:")
        print(pd.crosstab(
            np.where(
                comparison["Future_Return"] > 0,
                "Positive",
                np.where(
                    comparison["Future_Return"] < 0,
                    "Negative",
                    "Zero",
                ),
            ),
            comparison["Target"],
        ))

        result["return_target_rows_checked"] = len(comparison)

        result["mean_future_return_by_target"] = {
            str(k): float(v)
            for k, v in comparison.groupby("Target")[
                "Future_Return"
            ].mean().items()
        }

        # Check whether target agrees with the sign of future return.
        # This is a diagnostic only: the target may use a volatility threshold.
        sign_agreement = (
            (
                (comparison["Target"] == "Up")
                & (comparison["Future_Return"] > 0)
            )
            |
            (
                (comparison["Target"] == "Down")
                & (comparison["Future_Return"] < 0)
            )
        )

        print(
            "\nAgreement with simple return sign:",
            round(float(sign_agreement.mean()) * 100, 2),
            "%",
        )

        result["simple_sign_agreement"] = float(sign_agreement.mean())

    # Check columns that should not be model inputs.
    suspicious = [
        column
        for column in df.columns
        if any(
            term in column.lower()
            for term in [
                "future",
                "forward",
                "target",
                "label",
            ]
        )
    ]

    print("\nPotential target/leakage columns:")
    print(suspicious)

    result["potential_leakage_columns"] = suspicious

    return result


def main():
    print("TARGET AND DATASET INTEGRITY AUDIT")
    print("=" * 70)

    reports = {}

    for name, path in FILES.items():
        reports[name] = audit_file(name, path)

    print("\n" + "=" * 70)
    print("DATE SPLIT OVERLAP CHECK")
    print("=" * 70)

    date_sets = {}

    for name, path in FILES.items():
        if path.exists():
            df = pd.read_csv(path, usecols=lambda c: c in DATE_CANDIDATES)

            date_col = find_column(df, DATE_CANDIDATES)

            if date_col:
                dates = pd.to_datetime(
                    df[date_col],
                    errors="coerce",
                ).dropna()

                date_sets[name] = set(dates.dt.normalize())

    split_names = list(date_sets.keys())

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):
            first = split_names[i]
            second = split_names[j]

            overlap = date_sets[first] & date_sets[second]

            print(
                f"{first} vs {second}:",
                len(overlap),
                "overlapping dates",
            )

    output_file = REPORT_DIR / "target_alignment_audit.json"

    with open(output_file, "w") as file:
        json.dump(reports, file, indent=4, default=str)

    print("\nAudit report saved:", output_file)
    print("\nAudit completed.")


if __name__ == "__main__":
    main()