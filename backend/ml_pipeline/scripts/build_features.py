
from pathlib import Path
import json

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]

MARKET_DIR = BASE / "data" / "raw" / "market"
ELIGIBLE_DIR = BASE / "data" / "processed" / "market"
OUTPUT_DIR = BASE / "data" / "processed" / "technical"
REPORT_DIR = BASE / "data" / "reports"

HORIZONS = [5, 10, 20]

# Keep the same thresholds initially so we can compare
# the three prediction horizons using a consistent rule.
UP_THRESHOLD = 0.01
DOWN_THRESHOLD = -0.01

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def read_csv(path):
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.sort_values("Date")
    df = df.drop_duplicates("Date", keep="last")
    return df.set_index("Date")


def calculate_rsi(close, period=14):
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calculate_adx(df, period=14):
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = plus_dm.where(
        (plus_dm > minus_dm) & (plus_dm > 0), 0
    )

    minus_dm = minus_dm.where(
        (minus_dm > plus_dm) & (minus_dm > 0), 0
    )

    previous_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs()
    ], axis=1).max(axis=1)

    atr = tr.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    plus_di = 100 * plus_dm.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean() / atr.replace(0, np.nan)

    minus_di = 100 * minus_dm.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean() / atr.replace(0, np.nan)

    dx = (
        100 * (plus_di - minus_di).abs()
        / (plus_di + minus_di).replace(0, np.nan)
    )

    return dx.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()


def build_stock_features(df):
    df = df.copy()

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    # Price returns
    df["Return_1D"] = close.pct_change(1)
    df["Return_5D"] = close.pct_change(5)
    df["Return_10D"] = close.pct_change(10)
    df["Return_20D"] = close.pct_change(20)

    # Moving averages
    for period in [20, 50, 200]:
        sma = close.rolling(period).mean()
        df[f"SMA{period}_Ratio"] = close / sma - 1

    for period in [20, 50]:
        ema = close.ewm(
            span=period,
            adjust=False,
            min_periods=period
        ).mean()

        df[f"EMA{period}_Ratio"] = close / ema - 1

    # RSI
    df["RSI"] = calculate_rsi(close)

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26

    df["MACD_Signal"] = df["MACD"].ewm(
        span=9, adjust=False
    ).mean()

    df["MACD_Histogram"] = (
        df["MACD"] - df["MACD_Signal"]
    )

    # Volatility
    df["Historical_Volatility"] = (
        df["Return_1D"].rolling(20).std()
        * np.sqrt(252)
    )

    # Volume
    volume_avg = volume.rolling(20).mean()
    df["Volume_Ratio"] = volume / volume_avg.replace(0, np.nan)

    # ATR
    previous_close = close.shift(1)

    true_range = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = true_range.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    df["ATR_Ratio"] = df["ATR"] / close

    # ADX
    df["ADX"] = calculate_adx(df)

    # Bollinger Band width
    middle = close.rolling(20).mean()
    std = close.rolling(20).std()

    upper = middle + 2 * std
    lower_band = middle - 2 * std

    df["Bollinger_Width"] = (
        (upper - lower_band) / middle
    )

    # Stochastic oscillator
    lowest = low.rolling(14).min()
    highest = high.rolling(14).max()

    df["Stochastic_K"] = (
        100 * (close - lowest)
        / (highest - lowest).replace(0, np.nan)
    )

    return df


def load_market_features():
    market = {}

    benchmark_files = {
        "NSEI": "NSEI.csv",
        "NSEBANK": "NSEBANK.csv",
        "INDIAVIX": "INDIAVIX.csv"
    }

    for name, filename in benchmark_files.items():
        path = MARKET_DIR / filename

        if not path.exists():
            raise FileNotFoundError(path)

        df = read_csv(path)

        if "Close" not in df.columns:
            raise ValueError(f"Close missing in {filename}")

        close = df["Close"]

        if name == "NSEI":
            market["NIFTY_Return_1D"] = close.pct_change(1)
            market["NIFTY_Return_5D"] = close.pct_change(5)
            market["NIFTY_Return_20D"] = close.pct_change(20)

        elif name == "NSEBANK":
            market["BANKNIFTY_Return_1D"] = close.pct_change(1)
            market["BANKNIFTY_Return_5D"] = close.pct_change(5)

        elif name == "INDIAVIX":
            market["India_VIX"] = close
            market["India_VIX_Change_1D"] = close.pct_change(1)
            market["India_VIX_Change_5D"] = close.pct_change(5)

    return pd.DataFrame(market).sort_index()


def make_target(future_return):
    return np.select(
        [
            future_return < DOWN_THRESHOLD,
            future_return > UP_THRESHOLD
        ],
        [
            "Downward",
            "Upward"
        ],
        default="Sideways"
    )


def main():
    market_features = load_market_features()

    stock_files = sorted(ELIGIBLE_DIR.glob("*.csv"))

    if not stock_files:
        raise RuntimeError(
            "No eligible stock files found. Run prepare_eligible_data.py first."
        )

    horizon_data = {h: [] for h in HORIZONS}
    stock_summary = []

    for path in stock_files:
        symbol = path.stem.replace("_", ".")

        print("Processing:", symbol, flush=True)

        df = read_csv(path)

        required = ["Open", "High", "Low", "Close", "Volume"]

        if not all(col in df.columns for col in required):
            print("Skipping missing columns:", symbol)
            continue

        df = build_stock_features(df)

        # Add market information available on or before
        # each stock trading date.
        df = df.join(market_features, how="left")

        market_columns = list(market_features.columns)

        # Forward-fill only past market observations.
        df[market_columns] = df[market_columns].ffill()

        # Future returns are targets, never input features.
        for horizon in HORIZONS:
            future_return = (
                df["Close"].shift(-horizon) / df["Close"] - 1
            )

            sample = df.copy()

            sample["Future_Return"] = future_return
            sample["Target"] = make_target(future_return)
            sample["Horizon"] = horizon
            sample["Symbol"] = symbol
            sample["Date"] = sample.index

            feature_columns = [
                col for col in sample.columns
                if col not in [
                    "Open", "High", "Low", "Close", "Volume",
                    "Future_Return", "Target", "Horizon",
                    "Symbol", "Date"
                ]
            ]

            sample = sample.dropna(
                subset=feature_columns + ["Future_Return"]
            )

            sample = sample[
                ["Date", "Symbol", "Horizon"]
                + feature_columns
                + ["Future_Return", "Target"]
            ]

            horizon_data[horizon].append(sample)

        stock_summary.append({
            "symbol": symbol,
            "raw_rows": len(df),
            "first_date": str(df.index.min().date()),
            "last_date": str(df.index.max().date())
        })

    report = {
        "stocks_processed": len(stock_summary),
        "thresholds": {
            "downward_below": DOWN_THRESHOLD,
            "upward_above": UP_THRESHOLD
        },
        "horizons": {},
        "stocks": stock_summary
    }

    for horizon, frames in horizon_data.items():
        if not frames:
            continue

        combined = pd.concat(frames, ignore_index=True)
        combined = combined.sort_values(
            ["Date", "Symbol"]
        ).reset_index(drop=True)

        output = OUTPUT_DIR / f"training_{horizon}d.csv"
        combined.to_csv(output, index=False)

        distribution = (
            combined["Target"]
            .value_counts()
            .to_dict()
        )

        report["horizons"][str(horizon)] = {
            "rows": len(combined),
            "features": len(combined.columns) - 6,
            "class_distribution": distribution,
            "output_file": str(output)
        }

        print(f"\n{horizon}-DAY DATASET")
        print("Rows:", len(combined))
        print("Class distribution:", distribution)
        print("Saved:", output)

    report_path = REPORT_DIR / "feature_engineering_report.json"

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nFeature engineering completed.")
    print("Stocks processed:", len(stock_summary))
    print("Report:", report_path)


if __name__ == "__main__":
    main()
