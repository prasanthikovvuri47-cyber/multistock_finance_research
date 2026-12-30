"""Train and evaluate a Corsi (2009) HAR-RV realized volatility forecasting model.

Uses the cleaned multi-year daily OHLCV market CSVs in
`backend/ml_pipeline/data/processed/market/*.csv`, applies a strict
chronological train/test split with a 5-trading-day purge gap, and writes:
  - backend/ml_pipeline/models/har_rv/har_rv_model.joblib
  - backend/ml_pipeline/data/reports/har_rv_evaluation.json

Matches the exact inference contract in `app/services/har_rv_service.py`:
  input shape:  (n, 3) -> [RV_Daily, RV_Weekly (5d avg), RV_Monthly (22d avg)]
  output:       predicted next 5-day average daily realized variance (>= 0)
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


ML_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ML_DIR / "data" / "processed" / "market"
MODEL_OUT = ML_DIR / "models" / "har_rv" / "har_rv_model.joblib"
REPORT_OUT = ML_DIR / "data" / "reports" / "har_rv_evaluation.json"

HORIZON_DAYS = 5
TEST_START_DATE = "2024-01-01"
MIN_ROWS_PER_STOCK = 120


def build_stock_samples(csv_path: Path) -> pd.DataFrame | None:
    df = pd.read_csv(csv_path)
    if "Date" not in df.columns or "Close" not in df.columns:
        return None

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df.dropna(subset=["Date", "Close"]).sort_values("Date").drop_duplicates("Date")

    if len(df) < MIN_ROWS_PER_STOCK:
        return None

    returns = df["Close"].pct_change()
    rv = returns.pow(2)

    features = pd.DataFrame(
        {
            "Date": df["Date"],
            "Symbol": csv_path.stem,
            "RV_Daily": rv,
            "RV_Weekly": rv.rolling(5, min_periods=5).mean(),
            "RV_Monthly": rv.rolling(22, min_periods=22).mean(),
            # Next 5 trading days' average daily realized variance (strictly future)
            "Target_RV_5d": rv.shift(-1).rolling(HORIZON_DAYS).mean().shift(-(HORIZON_DAYS - 1)),
        }
    ).dropna()

    # Guard against extreme split/bad-tick outliers (daily return > 50% => rv > 0.25)
    features = features[
        (features["RV_Daily"] <= 0.25)
        & (features["Target_RV_5d"] <= 0.25)
    ]

    return features if not features.empty else None


def main() -> None:
    csv_files = sorted(DATA_DIR.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No market CSV files found in {DATA_DIR}")

    frames = []
    symbols_used = []
    for path in csv_files:
        sample = build_stock_samples(path)
        if sample is not None:
            frames.append(sample)
            symbols_used.append(path.stem)

    dataset = pd.concat(frames, ignore_index=True).sort_values("Date")
    test_start = pd.Timestamp(TEST_START_DATE)

    # Purge the last HORIZON_DAYS before test_start so train targets never overlap test period
    train_cutoff = test_start - pd.Timedelta(days=10)
    train_df = dataset[dataset["Date"] < train_cutoff]
    test_df = dataset[dataset["Date"] >= test_start]

    feature_cols = ["RV_Daily", "RV_Weekly", "RV_Monthly"]
    X_train = train_df[feature_cols].to_numpy(dtype=np.float64)
    y_train = train_df["Target_RV_5d"].to_numpy(dtype=np.float64)
    X_test = test_df[feature_cols].to_numpy(dtype=np.float64)
    y_test = test_df["Target_RV_5d"].to_numpy(dtype=np.float64)

    # Robust linear HAR-RV (Corsi 2009) resists COVID/crash variance outliers
    # while keeping positive weights across daily, weekly, and monthly RV.
    model = HuberRegressor(max_iter=500)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    baseline_pred = test_df["RV_Weekly"].to_numpy(dtype=np.float64)

    ann_true = np.sqrt(np.clip(y_test, 0, None) * 252) * 100
    ann_pred = np.sqrt(np.clip(y_pred, 0, None) * 252) * 100
    ann_base = np.sqrt(np.clip(baseline_pred, 0, None) * 252) * 100

    # Save artifacts
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_OUT)

    report = {
        "model_name": "HAR-RV (Corsi 2009, Huber robust regression)",
        "forecast_horizon_days": HORIZON_DAYS,
        "features": feature_cols,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "symbols_count": len(symbols_used),
        "symbols": symbols_used,
        "train_period": {
            "start": str(train_df["Date"].min().date()),
            "end": str(train_df["Date"].max().date()),
            "observations": int(len(train_df)),
        },
        "test_period": {
            "start": str(test_df["Date"].min().date()),
            "end": str(test_df["Date"].max().date()),
            "observations": int(len(test_df)),
        },
        "coefficients": {
            "intercept": float(model.intercept_),
            **{name: float(coef) for name, coef in zip(feature_cols, model.coef_)},
        },
        "test_metrics_variance": {
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "r2": float(r2_score(y_test, y_pred)),
            "baseline_rv_weekly_mae": float(mean_absolute_error(y_test, baseline_pred)),
            "baseline_rv_weekly_rmse": float(np.sqrt(mean_squared_error(y_test, baseline_pred))),
            "baseline_rv_weekly_r2": float(r2_score(y_test, baseline_pred)),
        },
        "test_metrics_annualized_vol_percent": {
            "mae": float(mean_absolute_error(ann_true, ann_pred)),
            "rmse": float(np.sqrt(mean_squared_error(ann_true, ann_pred))),
            "r2": float(r2_score(ann_true, ann_pred)),
            "baseline_rv_weekly_mae": float(mean_absolute_error(ann_true, ann_base)),
            "baseline_rv_weekly_rmse": float(np.sqrt(mean_squared_error(ann_true, ann_base))),
            "baseline_rv_weekly_r2": float(r2_score(ann_true, ann_base)),
        },
        "model_path": str(MODEL_OUT),
    }

    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
