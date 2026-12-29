"""HAR-RV volatility inference adapter.

It deliberately reports unavailable when a compatible trained artifact or
feature contract is absent; it does not substitute a fabricated forecast.
"""
from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
from typing import Any
import json
import joblib
import numpy as np
import yfinance as yf

ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "ml_pipeline" / "models" / "har_rv" / "har_rv_model.joblib"
META_PATH = ROOT / "ml_pipeline" / "data" / "reports" / "har_rv_evaluation.json"

def run_har_rv_analysis(symbol: str, period: str = "1y", interval: str = "1d") -> dict[str, Any]:
    base = {"symbol": symbol.upper(), "model": "HAR-RV", "retrieved_at": datetime.now(timezone.utc).isoformat()}
    if not MODEL_PATH.exists():
        return {**base, "status": "unavailable", "reason": f"Model artifact not found at {MODEL_PATH}. Train or place the validated HAR-RV artifact before enabling inference."}
    try:
        frame = yf.download(symbol, period=period, interval=interval, auto_adjust=True, progress=False)
        if frame is None or frame.empty or "Close" not in frame:
            return {**base, "status": "unavailable", "reason": "Historical close prices are unavailable."}
        close = frame["Close"]
        if getattr(close, "ndim", 1) == 2:
            close = close.iloc[:, 0]
        returns = close.pct_change().dropna()
        rv = returns.pow(2)
        if len(rv) < 22:
            return {**base, "status": "unavailable", "reason": "Insufficient observations for HAR-RV features."}
        features = np.array([[rv.iloc[-1], rv.tail(5).mean(), rv.tail(22).mean()]])
        model = joblib.load(MODEL_PATH)
        pred = float(np.asarray(model.predict(features)).reshape(-1)[0])
        if not np.isfinite(pred) or pred < 0:
            raise ValueError("Model returned an invalid variance forecast.")
        return {**base, "status": "success", "forecast_horizon_days": 5,
                "forecast_type": "Next 5-day average daily realized variance",
                "forecast_daily_variance_average": pred,
                "annualized_volatility_percent": float(np.sqrt(pred * 252) * 100),
                "latest_data_date": str(frame.index[-1].date()),
                "features": {"RV_Daily": float(features[0,0]), "RV_Weekly": float(features[0,1]), "RV_Monthly": float(features[0,2])},
                "data_source": "Yahoo Finance",
                "note": "Volatility forecast, not a stock-price direction prediction."}
    except Exception as exc:
        return {**base, "status": "error", "reason": f"{type(exc).__name__}: {exc}"}
