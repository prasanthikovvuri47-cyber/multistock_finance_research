
from pathlib import Path
import json
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw" / "market"
REPORT_DIR = BASE_DIR / "data" / "reports"

REQUIRED = ["Open", "High", "Low", "Close", "Volume"]


def validate_file(filepath):
    try:
        df = pd.read_csv(filepath, parse_dates=["Date"])

        missing_columns = [
            col for col in REQUIRED if col not in df.columns
        ]

        if missing_columns:
            return {
                "file": filepath.name,
                "status": "FAILED",
                "error": f"Missing columns: {missing_columns}"
            }

        duplicate_dates = int(df["Date"].duplicated().sum())

        numeric = df[REQUIRED].apply(
            pd.to_numeric, errors="coerce"
        )

        missing_values = int(numeric.isna().sum().sum())

        invalid_prices = int(
            (
                (numeric["High"] < numeric["Low"])
                | (numeric["High"] < numeric["Open"])
                | (numeric["High"] < numeric["Close"])
                | (numeric["Low"] > numeric["Open"])
                | (numeric["Low"] > numeric["Close"])
                | (numeric[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
            ).sum()
        )

        negative_volume = int((numeric["Volume"] < 0).sum())

        return {
            "file": filepath.name,
            "status": "PASSED" if (
                duplicate_dates == 0
                and missing_values == 0
                and invalid_prices == 0
                and negative_volume == 0
            ) else "WARNING",
            "rows": len(df),
            "start_date": str(df["Date"].min().date()),
            "end_date": str(df["Date"].max().date()),
            "duplicate_dates": duplicate_dates,
            "missing_values": missing_values,
            "invalid_prices": invalid_prices,
            "negative_volume": negative_volume
        }

    except Exception as error:
        return {
            "file": filepath.name,
            "status": "FAILED",
            "error": str(error)
        }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(DATA_DIR.glob("*.csv"))

    results = [validate_file(f) for f in files]

    passed = sum(r["status"] == "PASSED" for r in results)
    warning = sum(r["status"] == "WARNING" for r in results)
    failed = sum(r["status"] == "FAILED" for r in results)

    report = {
        "total_files": len(files),
        "passed": passed,
        "warnings": warning,
        "failed": failed,
        "details": results
    }

    output = REPORT_DIR / "market_data_quality_report.json"

    with open(output, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nDATA QUALITY SUMMARY")
    print("Total files:", len(files))
    print("Passed:", passed)
    print("Warnings:", warning)
    print("Failed:", failed)

    print("\nDETAILS")
    for item in results:
        print(item)

    print("\nReport saved:", output)


if __name__ == "__main__":
    main()
