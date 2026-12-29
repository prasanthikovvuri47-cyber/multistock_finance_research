
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import yfinance as yf


BASE_DIR = Path(__file__).resolve().parents[1]

STOCK_FILE = BASE_DIR / "config" / "stocks.txt"
OUTPUT_DIR = BASE_DIR / "data" / "raw" / "market"
REPORT_DIR = BASE_DIR / "data" / "reports"

PERIOD = "10y"
INTERVAL = "1d"

BENCHMARKS = [
    "^NSEI",
    "^NSEBANK",
    "^INDIAVIX",
]


def load_symbols():
    with open(STOCK_FILE, "r", encoding="utf-8") as file:
        return [
            line.strip()
            for line in file
            if line.strip() and not line.strip().startswith("#")
        ]


def download_symbol(symbol):
    print(f"Downloading {symbol}...", flush=True)

    try:
        data = yf.download(
            symbol,
            period=PERIOD,
            interval=INTERVAL,
            auto_adjust=True,
            progress=False,
            threads=False,
        )

        if data.empty:
            return None, "No data returned"

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        required = ["Open", "High", "Low", "Close", "Volume"]

        missing = [col for col in required if col not in data.columns]
        if missing:
            return None, f"Missing columns: {missing}"

        data = data[required].copy()
        data.index = pd.to_datetime(data.index)
        data.index.name = "Date"

        data = data[~data.index.duplicated(keep="last")]
        data = data.sort_index()
        data = data.replace([np.inf, -np.inf], np.nan)

        data = data.dropna(
            subset=["Open", "High", "Low", "Close"]
        )

        valid = (
            (data["High"] >= data["Low"])
            & (data["High"] >= data["Open"])
            & (data["High"] >= data["Close"])
            & (data["Low"] <= data["Open"])
            & (data["Low"] <= data["Close"])
        )

        invalid_rows = int((~valid).sum())
        data = data[valid]

        if data.empty:
            return None, "No valid rows after cleaning"

        filename = (
            symbol.replace("^", "").replace(".", "_") + ".csv"
        )

        filepath = OUTPUT_DIR / filename
        data.to_csv(filepath)

        return {
            "symbol": symbol,
            "file": str(filepath),
            "rows": len(data),
            "first_date": str(data.index.min().date()),
            "last_date": str(data.index.max().date()),
            "invalid_rows_removed": invalid_rows,
        }, None

    except Exception as error:
        return None, str(error)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    stocks = load_symbols()
    symbols = stocks + BENCHMARKS

    print(f"Stocks: {len(stocks)}")
    print(f"Benchmarks: {len(BENCHMARKS)}")
    print(f"Total symbols: {len(symbols)}")

    successful = []
    failed = []

    for symbol in symbols:
        result, error = download_symbol(symbol)

        if result:
            successful.append(result)
            print(
                f"SUCCESS: {symbol} - {result['rows']} rows"
            )
        else:
            failed.append({
                "symbol": symbol,
                "error": error,
            })
            print(f"FAILED: {symbol} - {error}")

        time.sleep(0.5)

    report = {
        "period": PERIOD,
        "interval": INTERVAL,
        "requested_symbols": len(symbols),
        "successful_count": len(successful),
        "failed_count": len(failed),
        "successful": successful,
        "failed": failed,
    }

    report_path = REPORT_DIR / "market_download_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nDOWNLOAD SUMMARY")
    print(f"Successful: {len(successful)}")
    print(f"Failed: {len(failed)}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
