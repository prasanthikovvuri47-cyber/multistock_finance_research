"""Chronological ML-based stock price forecasting for 7, 10, and 15 trading days.

Uses leakage-free lagged market features and direct multi-horizon scikit-learn
regression models trained strictly chronologically on historical OHLCV data.
Does not fabricate prices, use random splits, or promise prediction accuracy.
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.services.stock_data_service import fetch_stock_data, validate_symbol


SUPPORTED_HORIZONS = (7, 10, 15)
MODEL_NAME = "Ridge Regression (Chronological Multi-Horizon Lagged Features)"

MANDATORY_DISCLAIMER = (
    "DISCLAIMER: Future stock prices displayed in this chart are ML-generated "
    "predictions, not actual market prices. These estimates are uncertain and are "
    "not guaranteed. Actual market prices may differ significantly."
)

SECONDARY_DISCLAIMER = (
    "Predictions are based on historical data and model assumptions. They may not "
    "reflect future market events and should not be treated as guaranteed investment returns."
)


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def _build_feature_frame(close: pd.Series, volume: pd.Series | None = None) -> pd.DataFrame:
    df = pd.DataFrame({"close": close})
    df["ret_1d"] = close.pct_change(1)
    df["ret_3d"] = close.pct_change(3)
    df["ret_5d"] = close.pct_change(5)
    df["ret_10d"] = close.pct_change(10)
    df["ret_20d"] = close.pct_change(20)
    df["vol_5d"] = df["ret_1d"].rolling(5).std()
    df["vol_20d"] = df["ret_1d"].rolling(20).std()
    sma10 = close.rolling(10).mean()
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    df["sma10_ratio"] = (close / sma10) - 1.0
    df["sma20_ratio"] = (close / sma20) - 1.0
    df["sma50_ratio"] = (close / sma50) - 1.0
    df["rsi14"] = _compute_rsi(close, 14) / 100.0

    if volume is not None and len(volume) == len(close):
        vol_sma20 = volume.rolling(20).mean().replace(0.0, np.nan)
        df["vol_ratio"] = (volume / vol_sma20).fillna(1.0)
    else:
        df["vol_ratio"] = 1.0

    return df


FEATURE_COLS = [
    "ret_1d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "vol_5d",
    "vol_20d",
    "sma10_ratio",
    "sma20_ratio",
    "sma50_ratio",
    "rsi14",
    "vol_ratio",
]


def _evaluate_horizon(
    features: pd.DataFrame,
    close: pd.Series,
    step: int,
) -> dict[str, Any]:
    """Train a chronological Ridge model for `step` trading days ahead."""
    target_log_ret = np.log(close.shift(-step) / close)
    dataset = features[FEATURE_COLS].copy()
    dataset["target"] = target_log_ret
    dataset["base_close"] = close
    dataset["actual_future_close"] = close.shift(-step)
    dataset = dataset.replace([np.inf, -np.inf], np.nan).dropna()

    if len(dataset) < 60:
        raise ValueError(
            f"Insufficient historical data ({len(dataset)} rows) for {step}-day ML forecasting."
        )

    split_idx = max(40, int(len(dataset) * 0.8))
    if split_idx >= len(dataset) - 5:
        split_idx = len(dataset) - 5

    train_df = dataset.iloc[:split_idx]
    test_df = dataset.iloc[split_idx:]

    model = make_pipeline(StandardScaler(), Ridge(alpha=5.0))
    model.fit(train_df[FEATURE_COLS].values, train_df["target"].values)

    pred_log_ret = model.predict(test_df[FEATURE_COLS].values)
    # Clip extreme predicted log returns to +/- 35% to guard against outlier instability
    pred_log_ret = np.clip(pred_log_ret, -0.35, 0.35)
    pred_prices = test_df["base_close"].values * np.exp(pred_log_ret)
    actual_prices = test_df["actual_future_close"].values
    naive_prices = test_df["base_close"].values  # persistence baseline

    abs_err = np.abs(actual_prices - pred_prices)
    sq_err = (actual_prices - pred_prices) ** 2
    mape = float(np.mean(abs_err / np.maximum(actual_prices, 1e-8)) * 100.0)

    base_abs_err = np.abs(actual_prices - naive_prices)
    base_sq_err = (actual_prices - naive_prices) ** 2
    base_mape = float(np.mean(base_abs_err / np.maximum(actual_prices, 1e-8)) * 100.0)

    # Fit on all available labeled rows up to today for the live forward prediction
    full_model = make_pipeline(StandardScaler(), Ridge(alpha=5.0))
    full_model.fit(dataset[FEATURE_COLS].values, dataset["target"].values)

    latest_row = features[FEATURE_COLS].iloc[-1:]
    latest_pred_log_ret = float(np.clip(full_model.predict(latest_row.values)[0], -0.35, 0.35))
    latest_close = float(close.iloc[-1])
    predicted_price = latest_close * math.exp(latest_pred_log_ret)

    return {
        "step": step,
        "predicted_price": round(predicted_price, 2),
        "expected_change_percent": round(((predicted_price - latest_close) / latest_close) * 100.0, 2),
        "evaluation": {
            "test_samples": int(len(test_df)),
            "mae": round(float(np.mean(abs_err)), 2),
            "rmse": round(float(np.sqrt(np.mean(sq_err))), 2),
            "mape_percent": round(mape, 2),
            "baseline_mae": round(float(np.mean(base_abs_err)), 2),
            "baseline_rmse": round(float(np.sqrt(np.mean(base_sq_err))), 2),
            "baseline_mape_percent": round(base_mape, 2),
        },
    }


def run_ml_price_forecast(
    symbol: str,
    horizon: int = 7,
    period: str = "2y",
) -> dict[str, Any]:
    """Generate genuine chronological ML stock price forecasts for 7, 10, and 15 trading days."""
    symbol = validate_symbol(symbol)
    if horizon not in SUPPORTED_HORIZONS:
        raise ValueError("Horizon must be one of 7, 10, or 15 trading days.")

    raw = fetch_stock_data(symbol=symbol, period=period, interval="1d")
    if raw is None or raw.empty or "Close" not in raw.columns:
        raise ValueError(f"Historical price data is unavailable for {symbol}.")

    close = pd.to_numeric(raw["Close"], errors="coerce").dropna()
    close = close[close > 0]
    if len(close) < 120:
        raise ValueError(
            f"At least 120 historical trading days are required for ML price forecasting (found {len(close)})."
        )

    volume = pd.to_numeric(raw.loc[close.index, "Volume"], errors="coerce") if "Volume" in raw.columns else None
    features = _build_feature_frame(close, volume)

    latest_date = pd.Timestamp(close.index[-1])
    latest_close = float(close.iloc[-1])

    # Generate daily ML predictions for steps 1..15 (excluding weekends via business-day calendar)
    future_dates = pd.bdate_range(
        start=latest_date + pd.offsets.BDay(1),
        periods=15,
    )

    step_results: dict[int, dict[str, Any]] = {}
    for step in range(1, 16):
        step_results[step] = _evaluate_horizon(features, close, step)

    forecast_series = []
    for idx, fdate in enumerate(future_dates[:horizon], start=1):
        res = step_results[idx]
        forecast_series.append({
            "trading_day": idx,
            "date": fdate.date().isoformat(),
            "predicted_price": res["predicted_price"],
            "expected_change_percent": res["expected_change_percent"],
            "status": "ML Predicted Price",
        })

    historical_records = [
        {
            "date": pd.Timestamp(idx).date().isoformat(),
            "price": round(float(val), 2),
            "status": "Actual Price",
        }
        for idx, val in close.tail(120).items()
    ]

    selected_eval = step_results[horizon]["evaluation"]

    return {
        "symbol": symbol,
        "horizon_days": horizon,
        "supported_horizons": list(SUPPORTED_HORIZONS),
        "latest_actual_date": latest_date.date().isoformat(),
        "latest_actual_price": round(latest_close, 2),
        "predicted_price_7d": step_results[7]["predicted_price"],
        "predicted_price_10d": step_results[10]["predicted_price"],
        "predicted_price_15d": step_results[15]["predicted_price"],
        "selected_predicted_price": step_results[horizon]["predicted_price"],
        "expected_change_percent": step_results[horizon]["expected_change_percent"],
        "forecast_start_date": forecast_series[0]["date"],
        "forecast_end_date": forecast_series[-1]["date"],
        "historical_range": {
            "start_date": historical_records[0]["date"],
            "end_date": historical_records[-1]["date"],
            "observations": int(len(close)),
        },
        "historical_data": historical_records,
        "forecast_data": forecast_series,
        "model_name": MODEL_NAME,
        "forecasting_type": "Machine Learning (Chronological Multi-Horizon Regression)",
        "evaluation": selected_eval,
        "last_updated": datetime.now(timezone.utc).isoformat(),
        "disclaimer": MANDATORY_DISCLAIMER,
        "secondary_disclaimer": SECONDARY_DISCLAIMER,
        "limitations": [
            "Models are trained chronologically on historical market prices and technical lag features only.",
            "Out-of-sample MAE, RMSE, and MAPE reflect past test-window performance and do not guarantee future accuracy.",
            "Sudden earnings surprises, macro shocks, or corporate actions are not captured by price-only features.",
            "Trading calendar excludes weekends via business-day offsets; exchange-specific holidays may differ.",
        ],
    }
