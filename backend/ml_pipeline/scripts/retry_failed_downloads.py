
from pathlib import Path
import json
import time

import pandas as pd
import numpy as np
import yfinance as yf

BASE_DIR = Path(__file__).resolve().parents[1]

REPORT_PATH = BASE_DIR / "data/reports/market_download_report.json"
OUTPUT_DIR = BASE_DIR / "data/raw/market"

def download_symbol(symbol):
    filename = symbol.replace("^", "").replace(".", "_") + ".csv"
    filepath = OUTPUT_DIR / filename

    # Keep existing successful files.
    if filepath.exists() and filepath.stat().st_size > 100:
        print(f"SKIPPING existing file: {symbol}")
        return True, "Already downloaded"

    for attempt in range(1, 4):
        try:
            print(f"{symbol}: attempt {attempt}/3", flush=True)

            data = yf.download(
                symbol,
                period="10y",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=30,
            )

            if data.empty:
                print("Empty response. Retrying...")
                time.sleep(5 * attempt)
                continue

            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            required = ["Open", "High", "Low", "Close", "Volume"]

            if not all(col in data.columns for col in required):
                print("Required columns missing.")
                time.sleep(5 * attempt)
                continue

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

            data = data[valid]

            if data.empty:
                print("No valid rows.")
                time.sleep(5 * attempt)
                continue

            data.to_csv(filepath)

            print(f"SUCCESS: {symbol}, {len(data)} rows")
            return True, f"{len(data)} rows downloaded"

        except Exception as error:
            print(f"ERROR: {error}")
            time.sleep(5 * attempt)

    return False, "Failed after 3 attempts"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "r", encoding="utf-8") as file:
        report = json.load(file)

    failed_symbols = [
        item["symbol"] for item in report["failed"]
    ]

    print("Symbols to retry:", failed_symbols)

    successful = []
    failed = []

    for symbol in failed_symbols:
        ok, message = download_symbol(symbol)

        if ok:
            successful.append({
                "symbol": symbol,
                "message": message
            })
        else:
            failed.append({
                "symbol": symbol,
                "error": message
            })

        time.sleep(2)

    print("\nRETRY SUMMARY")
    print("Recovered:", len(successful))
    print("Still failed:", len(failed))

    print("\nRecovered symbols:")
    for item in successful:
        print(item)

    print("\nRemaining failures:")
    for item in failed:
        print(item)

    retry_report = {
        "recovered": successful,
        "failed": failed
    }

    retry_path = BASE_DIR / "data/reports/retry_report.json"

    with open(retry_path, "w", encoding="utf-8") as file:
        json.dump(retry_report, file, indent=4)

    print("\nRetry report:", retry_path)


if __name__ == "__main__":
    main()
