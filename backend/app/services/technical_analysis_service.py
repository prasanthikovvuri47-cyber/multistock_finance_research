
import os
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from app.services.stock_data_service import get_stock_analysis


# ==========================================================
# CONFIGURATION
# ==========================================================

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "models"
    / "technical"
    / "technical_random_forest.joblib"
)

FEATURES = [
    "Return_1D",
    "Return_5D",
    "SMA20_Ratio",
    "SMA50_Ratio",
    "SMA200_Ratio",
    "EMA20_Ratio",
    "EMA50_Ratio",
    "RSI",
    "MACD",
    "MACD_Signal",
    "MACD_Histogram",
    "Historical_Volatility",
    "Volume_Ratio"
]

CLASS_NAMES = {
    0: "Downward",
    1: "Sideways",
    2: "Upward"
}


# ==========================================================
# DATAFRAME COLUMN HELPER
# ==========================================================

def get_column(data, column_name):

    for column in data.columns:

        if str(column).lower() == column_name.lower():

            return data[column]

    raise ValueError(
        f"Required column '{column_name}' not found."
    )


# ==========================================================
# PREPARE ML FEATURES
# ==========================================================

def prepare_ml_features(historical_data):

    data = historical_data.copy()

    close = pd.to_numeric(
        get_column(data, "Close"),
        errors="coerce"
    )

    volume = pd.to_numeric(
        get_column(data, "Volume"),
        errors="coerce"
    )

    features = pd.DataFrame(index=data.index)

    # Returns
    features["Return_1D"] = close.pct_change()

    features["Return_5D"] = close.pct_change(5)

    # SMA
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()

    features["SMA20_Ratio"] = close / sma20 - 1
    features["SMA50_Ratio"] = close / sma50 - 1
    features["SMA200_Ratio"] = close / sma200 - 1

    # EMA
    ema20 = close.ewm(
        span=20,
        min_periods=20,
        adjust=False
    ).mean()

    ema50 = close.ewm(
        span=50,
        min_periods=50,
        adjust=False
    ).mean()

    features["EMA20_Ratio"] = close / ema20 - 1
    features["EMA50_Ratio"] = close / ema50 - 1

    # RSI
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss

    features["RSI"] = 100 - (100 / (1 + rs))

    features.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI"
    ] = 100

    features.loc[
        (avg_gain == 0) & (avg_loss > 0),
        "RSI"
    ] = 0

    # Normalized MACD
    ema12 = close.ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False
    ).mean()

    raw_macd = ema12 - ema26

    features["MACD"] = raw_macd / close

    features["MACD_Signal"] = features["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    features["MACD_Histogram"] = (
        features["MACD"] - features["MACD_Signal"]
    )

    # Historical volatility
    features["Historical_Volatility"] = (
        close.pct_change()
        .rolling(20)
        .std()
        * np.sqrt(252)
        * 100
    )

    # Volume ratio
    average_volume = volume.rolling(20).mean()

    features["Volume_Ratio"] = (
        volume / average_volume.replace(0, np.nan)
    )

    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )

    latest_features = features[FEATURES].iloc[[-1]]

    if latest_features.isnull().any().any():

        raise ValueError(
            "Not enough valid historical data to calculate "
            "all ML features. Use at least 200 trading days."
        )

    return latest_features


# ==========================================================
# LOAD MODEL AND GENERATE PREDICTION
# ==========================================================

def run_technical_ml_prediction(historical_data):

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Technical ML model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    latest_features = prepare_ml_features(
        historical_data
    )

    prediction = int(
        model.predict(latest_features)[0]
    )

    probability_values = model.predict_proba(
        latest_features
    )[0]

    probabilities = {}

    for class_value, probability in zip(
        model.classes_,
        probability_values
    ):

        class_name = CLASS_NAMES.get(
            int(class_value),
            str(class_value)
        )

        probabilities[class_name] = round(
            float(probability) * 100,
            2
        )

    return {
        "prediction": CLASS_NAMES.get(
            prediction,
            "Unknown"
        ),
        "prediction_code": prediction,
        "prediction_horizon": "5 trading days",
        "model": "Random Forest",
        "model_status": "Experimental - below baseline accuracy",
        "test_accuracy": 32.13,
        "majority_class_baseline": 41.74,
        "model_scores_percent": probabilities,
        "score_note": (
            "These are model output scores, not calibrated "
            "probabilities or guaranteed future returns."
        )
    }


# ==========================================================
# TECHNICAL CONDITIONS
# ==========================================================

def generate_technical_conditions(
    close,
    sma20,
    sma50,
    sma200,
    ema20,
    ema50,
    rsi,
    macd,
    macd_signal,
    historical_volatility
):

    conditions = []

    # Moving average trend
    if close > sma20 and close > sma50:

        conditions.append({
            "name": "Moving Average Trend",
            "status": "Bullish",
            "description": (
                "Price is above SMA20 and SMA50."
            )
        })

    elif close < sma20 and close < sma50:

        conditions.append({
            "name": "Moving Average Trend",
            "status": "Bearish",
            "description": (
                "Price is below SMA20 and SMA50."
            )
        })

    else:

        conditions.append({
            "name": "Moving Average Trend",
            "status": "Neutral",
            "description": (
                "Price is between the short-term moving-average conditions."
            )
        })

    # Long-term trend
    if close > sma200:

        conditions.append({
            "name": "Long-Term Trend",
            "status": "Bullish",
            "description": "Price is above SMA200."
        })

    else:

        conditions.append({
            "name": "Long-Term Trend",
            "status": "Bearish",
            "description": "Price is below SMA200."
        })

    # EMA trend
    if ema20 > ema50:

        conditions.append({
            "name": "EMA Trend",
            "status": "Bullish",
            "description": "EMA20 is above EMA50."
        })

    else:

        conditions.append({
            "name": "EMA Trend",
            "status": "Bearish",
            "description": "EMA20 is below EMA50."
        })

    # RSI
    if rsi >= 70:

        conditions.append({
            "name": "RSI",
            "status": "Overbought",
            "description": "RSI is at or above 70."
        })

    elif rsi <= 30:

        conditions.append({
            "name": "RSI",
            "status": "Oversold",
            "description": "RSI is at or below 30."
        })

    else:

        conditions.append({
            "name": "RSI",
            "status": "Neutral",
            "description": "RSI is between 30 and 70."
        })

    # MACD
    if macd > macd_signal:

        conditions.append({
            "name": "MACD Momentum",
            "status": "Bullish",
            "description": "MACD is above its signal line."
        })

    else:

        conditions.append({
            "name": "MACD Momentum",
            "status": "Bearish",
            "description": "MACD is below its signal line."
        })

    # Golden Cross / Death Cross
    if sma50 > sma200:

        conditions.append({
            "name": "Moving Average Crossover",
            "status": "Golden Cross",
            "description": "SMA50 is above SMA200."
        })

    elif sma50 < sma200:

        conditions.append({
            "name": "Moving Average Crossover",
            "status": "Death Cross",
            "description": "SMA50 is below SMA200."
        })

    else:

        conditions.append({
            "name": "Moving Average Crossover",
            "status": "Neutral",
            "description": "SMA50 and SMA200 are equal."
        })

    # Volatility
    if historical_volatility >= 40:

        volatility_status = "High"

    elif historical_volatility >= 20:

        volatility_status = "Moderate"

    else:

        volatility_status = "Low"

    conditions.append({
        "name": "Historical Volatility",
        "status": volatility_status,
        "description": (
            f"20-day annualized historical volatility is "
            f"{historical_volatility:.2f}%."
        )
    })

    return conditions


# ==========================================================
# MAIN TECHNICAL ANALYSIS AGENT
# ==========================================================

def run_technical_analysis(
    symbol,
    period="1y",
    interval="1d"
):

    result = get_stock_analysis(
        symbol=symbol,
        period=period,
        interval=interval
    )

    historical_data = result["historical_data"]

    if historical_data is None or historical_data.empty:

        raise ValueError(
            "Historical stock data is not available."
        )

    # Calculate latest indicators
    close_series = pd.to_numeric(
        get_column(historical_data, "Close"),
        errors="coerce"
    )

    close = float(close_series.iloc[-1])

    sma20 = float(
        close_series.rolling(20).mean().iloc[-1]
    )

    sma50 = float(
        close_series.rolling(50).mean().iloc[-1]
    )

    sma200 = float(
        close_series.rolling(200).mean().iloc[-1]
    )

    ema20 = float(
        close_series.ewm(
            span=20,
            min_periods=20,
            adjust=False
        ).mean().iloc[-1]
    )

    ema50 = float(
        close_series.ewm(
            span=50,
            min_periods=50,
            adjust=False
        ).mean().iloc[-1]
    )

    # RSI
    delta = close_series.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss

    rsi_series = 100 - (100 / (1 + rs))

    rsi = float(rsi_series.iloc[-1])

    if avg_loss.iloc[-1] == 0 and avg_gain.iloc[-1] > 0:
        rsi = 100.0

    elif avg_gain.iloc[-1] == 0 and avg_loss.iloc[-1] > 0:
        rsi = 0.0

    # MACD
    ema12 = close_series.ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = close_series.ewm(
        span=26,
        adjust=False
    ).mean()

    macd_series = ema12 - ema26

    macd_signal_series = macd_series.ewm(
        span=9,
        adjust=False
    ).mean()

    macd = float(macd_series.iloc[-1])

    macd_signal = float(
        macd_signal_series.iloc[-1]
    )

    macd_histogram = macd - macd_signal

    # Historical volatility
    historical_volatility = float(
        close_series.pct_change()
        .rolling(20)
        .std()
        .iloc[-1]
        * np.sqrt(252)
        * 100
    )

    indicator_values = [
        close, sma20, sma50, sma200,
        ema20, ema50, rsi, macd,
        macd_signal, historical_volatility
    ]

    if not np.isfinite(indicator_values).all():

        raise ValueError(
            "Not enough historical data to calculate "
            "technical indicators. Please use a longer period."
        )

    # Technical conditions
    conditions = generate_technical_conditions(
        close=close,
        sma20=sma20,
        sma50=sma50,
        sma200=sma200,
        ema20=ema20,
        ema50=ema50,
        rsi=rsi,
        macd=macd,
        macd_signal=macd_signal,
        historical_volatility=historical_volatility
    )

    # Experimental ML prediction
    ml_result = run_technical_ml_prediction(
        historical_data
    )

    # Return complete result
    return {
        "symbol": result["symbol"],

        "analysis_type": "Technical Analysis Agent",

        "period": period,

        "interval": interval,

        "latest_date": str(
            historical_data.index[-1]
        ),

        "indicators": {
            "close": round(close, 2),
            "sma20": round(sma20, 2),
            "sma50": round(sma50, 2),
            "sma200": round(sma200, 2),
            "ema20": round(ema20, 2),
            "ema50": round(ema50, 2),
            "rsi14": round(rsi, 2),
            "macd": round(macd, 4),
            "macd_signal": round(macd_signal, 4),
            "macd_histogram": round(macd_histogram, 4),
            "historical_volatility_20d": round(
                historical_volatility, 2
            )
        },

        "technical_conditions": conditions,

        "ml_analysis": ml_result,

        "historical_data": historical_data,

        "metadata": {
            "source": "Yahoo Finance",
            "prediction_horizon": "5 trading days",
            "ml_model": "Random Forest",
            "ml_status": "Experimental"
        }
    }
