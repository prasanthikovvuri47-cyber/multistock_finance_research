import json
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_DIR = BASE_DIR / "data" / "processed" / "technical"
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "splits"
REPORT_DIR = BASE_DIR / "data" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [5, 10, 20]

SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}


def create_split(horizon):

    input_file = INPUT_DIR / f"training_{horizon}d.csv"

    print(f"\nProcessing {horizon}-day dataset...")

    df = pd.read_csv(input_file, parse_dates=["Date"])

    dates = sorted(df["Date"].dropna().unique())
    total_dates = len(dates)

    first_boundary = int(total_dates * 0.70)
    second_boundary = int(total_dates * 0.85)

    # Purge horizon trading dates before each boundary.
    train_end = first_boundary - horizon
    validation_end = second_boundary - horizon

    if train_end <= 0 or validation_end <= first_boundary:
        raise ValueError(
            f"Not enough dates for {horizon}-day split."
        )

    train_dates = set(dates[:train_end])

    validation_dates = set(
        dates[first_boundary:validation_end]
    )

    test_dates = set(dates[second_boundary:])

    splits = {
        "train": train_dates,
        "validation": validation_dates,
        "test": test_dates,
    }

    report = {
        "horizon": horizon,
        "total_dates": total_dates,
        "purge_dates": horizon,
        "splits": {},
    }

    for split_name, selected_dates in splits.items():

        split_df = df[df["Date"].isin(selected_dates)].copy()

        if split_df.empty:
            raise ValueError(
                f"{split_name} dataset is empty for {horizon}-day."
            )

        output_file = (
            OUTPUT_DIR /
            f"{split_name}_{horizon}d.csv"
        )

        split_df.to_csv(output_file, index=False)

        report["splits"][split_name] = {
            "rows": len(split_df),
            "unique_dates": split_df["Date"].nunique(),
            "first_date": str(split_df["Date"].min().date()),
            "last_date": str(split_df["Date"].max().date()),
            "class_counts": {
                str(k): int(v)
                for k, v in split_df["Target"].value_counts().items()
            },
        }

        print(
            f"{split_name}: "
            f"{len(split_df)} rows | "
            f"{split_df['Date'].min().date()} to "
            f"{split_df['Date'].max().date()}"
        )

    # Verify chronological ordering and separation.
    train_last = max(train_dates)
    validation_first = min(validation_dates)
    validation_last = max(validation_dates)
    test_first = min(test_dates)

    assert train_last < validation_first
    assert validation_last < test_first

    report["status"] = "PASSED"

    return report


def main():

    all_reports = []

    for horizon in HORIZONS:
        result = create_split(horizon)
        all_reports.append(result)

    report_file = (
        REPORT_DIR / "time_split_report.json"
    )

    with open(report_file, "w") as file:
        json.dump(all_reports, file, indent=4)

    print("\nAll chronological splits completed.")
    print(f"Report saved: {report_file}")


if __name__ == "__main__":
    main()
