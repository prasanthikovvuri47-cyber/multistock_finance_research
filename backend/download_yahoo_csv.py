"""Download adjusted daily OHLCV from Yahoo Finance into per-symbol CSV files."""
from __future__ import annotations
import json
import time
from pathlib import Path
import pandas as pd
import yfinance as yf

BASE = Path(__file__).resolve().parent
RAW_DIR = BASE / "data" / "raw" / "yahoo"
REPORT_DIR = BASE / "data" / "reports"
STOCKS = [
    "INFY.NS", "TCS.NS", "HCLTECH.NS", "WIPRO.NS", "RELIANCE.NS",
    "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS", "ITC.NS", "LT.NS", "^NSEI"
]
PERIOD = "10y"
REQUIRED = ["Open", "High", "Low", "Close", "Volume"]

def normalize_columns(frame):
    if isinstance(frame.columns, pd.MultiIndex):
        for level in range(frame.columns.nlevels):
            vals = frame.columns.get_level_values(level)
            if set(REQUIRED).issubset(set(map(str, vals))):
                frame.columns = vals
                break
    frame.columns = [str(c) for c in frame.columns]
    if not set(REQUIRED).issubset(frame.columns):
        rename = {}
        for col in frame.columns:
            for field in REQUIRED:
                if col.startswith(field + "_") or col.endswith("_" + field):
                    rename[col] = field
        frame = frame.rename(columns=rename)
    return frame

def download_symbol(symbol):
    last_error = None
    for attempt in range(1, 4):
        try:
            df = yf.download(
                symbol, period=PERIOD, interval="1d",
                auto_adjust=True, actions=False,
                progress=False, threads=False
            )
            if df is not None and not df.empty:
                break
            last_error = "Yahoo Finance returned no data"
        except Exception as exc:
            last_error = str(exc)
        if attempt < 3:
            time.sleep(2)
    else:
        return {"symbol": symbol, "status": "failed", "error": last_error}

    df = normalize_columns(df.copy())
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return {"symbol": symbol, "status": "failed",
                "error": f"Missing columns: {missing}"}

    df = df[REQUIRED].copy()
    df.index = pd.to_datetime(df.index, errors="coerce")
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "Date"
    for c in REQUIRED:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    downloaded = len(df)
    duplicates = int(df.index.duplicated().sum())
    df = df[~df.index.duplicated(keep="last")].sort_index()
    valid = (
        df[REQUIRED].notna().all(axis=1) &
        (df["Open"] > 0) & (df["High"] > 0) &
        (df["Low"] > 0) & (df["Close"] > 0) &
        (df["Volume"] >= 0) &
        (df["High"] >= df[["Open", "Close", "Low"]].max(axis=1)) &
        (df["Low"] <= df[["Open", "Close", "High"]].min(axis=1))
    )
    invalid = int((~valid).sum())
    df = df.loc[valid]
    if len(df) < 250:
        return {"symbol": symbol, "status": "failed",
                "error": f"Only {len(df)} valid rows"}

    filename = symbol.replace("^", "").replace(".", "_") + ".csv"
    path = RAW_DIR / filename
    df.to_csv(path, date_format="%Y-%m-%d", float_format="%.8f")
    return {
        "symbol": symbol, "status": "success",
        "file": str(path.relative_to(BASE)),
        "rows_downloaded": downloaded, "rows_saved": len(df),
        "duplicates_removed": duplicates, "invalid_rows_removed": invalid,
        "first_date": df.index.min().strftime("%Y-%m-%d"),
        "last_date": df.index.max().strftime("%Y-%m-%d"),
        "price_basis": "auto_adjust=True"
    }

def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for symbol in STOCKS:
        print(f"Downloading {symbol}...", flush=True)
        result = download_symbol(symbol)
        results.append(result)
        print(result)
        time.sleep(0.5)
    report = {
        "provider": "Yahoo Finance via yfinance",
        "period_requested": PERIOD, "interval": "1d",
        "auto_adjust": True, "results": results
    }
    report_path = REPORT_DIR / "yahoo_csv_data_quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {sum(r['status']=='success' for r in results)}/{len(results)} datasets.")
    print(f"Report: {report_path}")
    if not any(r["status"] == "success" for r in results):
        raise SystemExit("No CSV datasets downloaded successfully.")

if __name__ == "__main__":
    main()
