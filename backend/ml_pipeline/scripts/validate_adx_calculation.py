from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path(__file__).resolve().parents[1]

DATA_DIR = BASE / "data" / "processed" / "market"
REPORT_DIR = BASE / "data" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

PERIOD = 14


def calculate_original_adx(df, period=14):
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


def calculate_corrected_adx(df, period=14):
    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    high_diff = high.diff()
    low_diff = -low.diff()

    # Calculate both directional movements independently.
    plus_dm = high_diff.where(
        (high_diff > low_diff) & (high_diff > 0),
        0.0
    )

    minus_dm = low_diff.where(
        (low_diff > high_diff) & (low_diff > 0),
        0.0
    )

    previous_close = close.shift(1)

    true_range = pd.concat([
        high - low,
        (high - previous_close).abs(),
        (low - previous_close).abs()
    ], axis=1).max(axis=1)

    atr = true_range.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    plus_smoothed = plus_dm.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    minus_smoothed = minus_dm.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    plus_di = 100 * plus_smoothed / atr.replace(0, np.nan)

    minus_di = 100 * minus_smoothed / atr.replace(0, np.nan)

    denominator = (plus_di + minus_di).replace(0, np.nan)

    dx = 100 * (plus_di - minus_di).abs() / denominator

    adx = dx.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    return adx


def audit_stock(path):
    df = pd.read_csv(path, parse_dates=["Date"])

    df = df.sort_values("Date")
    df = df.drop_duplicates("Date", keep="last")

    required = ["High", "Low", "Close"]

    if not all(column in df.columns for column in required):
        print("Skipping:", path.name)
        return None

    original = calculate_original_adx(df, PERIOD)

    corrected = calculate_corrected_adx(df, PERIOD)

    comparison = pd.DataFrame({
        "Original_ADX": original,
        "Corrected_ADX": corrected
    }).dropna()

    if comparison.empty:
        return None

    difference = (
        comparison["Corrected_ADX"]
        - comparison["Original_ADX"]
    )

    result = {
        "symbol": path.stem,
        "observations": len(comparison),
        "original_mean": float(original.mean()),
        "corrected_mean": float(corrected.mean()),
        "mean_absolute_difference": float(difference.abs().mean()),
        "maximum_absolute_difference": float(difference.abs().max()),
        "correlation": float(
            comparison["Original_ADX"].corr(
                comparison["Corrected_ADX"]
            )
        ),
        "original_min": float(original.min()),
        "original_max": float(original.max()),
        "corrected_min": float(corrected.min()),
        "corrected_max": float(corrected.max()),
    }

    return result


def main():
    files = sorted(DATA_DIR.glob("*.csv"))

    print("=" * 65)
    print("ADX CALCULATION COMPARISON")
    print("=" * 65)

    results = []

    for path in files:
        result = audit_stock(path)

        if result is not None:
            results.append(result)

            print(
                f"\n{result['symbol']}: "
                f"MAE difference = "
                f"{result['mean_absolute_difference']:.6f}"
            )

    if not results:
        print("No eligible stock files found.")
        return

    report = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)

    print(report[[
        "symbol",
        "mean_absolute_difference",
        "maximum_absolute_difference",
        "correlation"
    ]].to_string(index=False))

    print("\nAverage ADX difference:")
    print(report["mean_absolute_difference"].mean())

    output = REPORT_DIR / "adx_calculation_comparison.csv"

    report.to_csv(output, index=False)

    print("\nReport saved:", output)
    print("\nADX comparison completed.")


if __name__ == "__main__":
    main()