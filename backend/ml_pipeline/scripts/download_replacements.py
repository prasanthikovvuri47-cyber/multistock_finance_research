
from pathlib import Path
import time
import pandas as pd
import yfinance as yf

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "data" / "raw" / "market"
OUT.mkdir(parents=True, exist_ok=True)

symbols = ["LTM.NS", "TMPV.NS"]

for symbol in symbols:
    print(f"\nDownloading {symbol}...")

    for attempt in range(1, 4):
        try:
            data = yf.download(
                symbol,
                period="10y",
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=30
            )

            if data.empty:
                print(f"Empty response: attempt {attempt}")
                time.sleep(5 * attempt)
                continue

            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)

            required = ["Open", "High", "Low", "Close", "Volume"]

            if not all(c in data.columns for c in required):
                print("Required columns missing")
                break

            data = data[required].dropna(
                subset=["Open", "High", "Low", "Close"]
            )

            data = data[~data.index.duplicated(keep="last")]
            data = data.sort_index()

            filename = symbol.replace(".", "_") + ".csv"
            path = OUT / filename
            data.to_csv(path)

            print(f"SUCCESS: {symbol}")
            print("Rows:", len(data))
            print("First date:", data.index.min())
            print("Last date:", data.index.max())
            break

        except Exception as error:
            print(f"Attempt {attempt} failed: {error}")
            time.sleep(5 * attempt)
    else:
        print(f"FAILED: {symbol}")
