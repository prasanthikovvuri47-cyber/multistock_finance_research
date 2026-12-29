
from pathlib import Path
import json
import pandas as pd

BASE = Path(__file__).resolve().parents[1]

RAW_DIR = BASE / "data" / "raw" / "market"
OUT_DIR = BASE / "data" / "processed" / "market"
REPORT_DIR = BASE / "data" / "reports"

OUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# First trading date of the merged LTIMindtree entity.
CUTOFFS = {
    "LTM.NS": "2022-12-05",
    "TMPV.NS": "2025-10-14",
}

# TMPV has insufficient history for the initial
# multi-year training experiments.
EXCLUDE_FROM_INITIAL_TRAINING = {"TMPV.NS"}


def filename_for(symbol):
    return symbol.replace("^", "").replace(".", "_") + ".csv"


def main():
    symbols = [
        line.strip()
        for line in open(BASE / "config" / "stocks.txt")
        if line.strip()
    ]

    summary = []

    for symbol in symbols:
        filename = filename_for(symbol)
        source = RAW_DIR / filename

        if not source.exists():
            print("MISSING:", symbol)
            continue

        df = pd.read_csv(source, parse_dates=["Date"])
        df = df.sort_values("Date")
        df = df.drop_duplicates(subset=["Date"], keep="last")

        original_rows = len(df)

        if symbol in CUTOFFS:
            cutoff = pd.Timestamp(CUTOFFS[symbol])
            df = df[df["Date"] >= cutoff].copy()

        excluded = symbol in EXCLUDE_FROM_INITIAL_TRAINING

        if not excluded:
            output = OUT_DIR / filename
            df.to_csv(output, index=False)

        summary.append({
            "symbol": symbol,
            "raw_rows": original_rows,
            "eligible_rows": len(df),
            "first_date": str(df["Date"].min().date()) if len(df) else None,
            "last_date": str(df["Date"].max().date()) if len(df) else None,
            "included_in_initial_training": not excluded,
        })

        print(
            symbol,
            "eligible rows:", len(df),
            "training:", not excluded
        )

    report = {
        "training_stock_count": sum(
            x["included_in_initial_training"] for x in summary
        ),
        "excluded_stock_count": sum(
            not x["included_in_initial_training"] for x in summary
        ),
        "stocks": summary,
    }

    report_path = REPORT_DIR / "eligible_data_report.json"

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=4)

    print("\nELIGIBILITY SUMMARY")
    print("Training stocks:", report["training_stock_count"])
    print("Excluded stocks:", report["excluded_stock_count"])
    print("Report:", report_path)


if __name__ == "__main__":
    main()
