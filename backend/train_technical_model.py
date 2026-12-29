
import os
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")


# =====================================================
# CONFIGURATION
# =====================================================

STOCKS = [
    "INFY.NS",
    "TCS.NS",
    "HCLTECH.NS",
    "WIPRO.NS",
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "ITC.NS",
    "LT.NS"
]

PERIOD = "5y"
HORIZON = 5

UPWARD_THRESHOLD = 0.01
DOWNWARD_THRESHOLD = -0.01

MODEL_DIR = os.path.join(
    os.path.dirname(__file__),
    "models",
    "technical"
)

os.makedirs(MODEL_DIR, exist_ok=True)


# =====================================================
# FEATURES
# =====================================================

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


# =====================================================
# CALCULATE TECHNICAL FEATURES
# =====================================================

def calculate_features(data):

    data = data.copy()

    close = data["Close"]
    volume = data["Volume"]

    # -------------------------------------------------
    # RETURNS
    # -------------------------------------------------

    data["Return_1D"] = close.pct_change()

    data["Return_5D"] = close.pct_change(5)

    # -------------------------------------------------
    # SIMPLE MOVING AVERAGES
    # -------------------------------------------------

    sma20 = close.rolling(window=20).mean()
    sma50 = close.rolling(window=50).mean()
    sma200 = close.rolling(window=200).mean()

    data["SMA20_Ratio"] = close / sma20 - 1
    data["SMA50_Ratio"] = close / sma50 - 1
    data["SMA200_Ratio"] = close / sma200 - 1

    # -------------------------------------------------
    # EXPONENTIAL MOVING AVERAGES
    # -------------------------------------------------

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

    data["EMA20_Ratio"] = close / ema20 - 1
    data["EMA50_Ratio"] = close / ema50 - 1

    # -------------------------------------------------
    # RSI 14
    # -------------------------------------------------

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

    data["RSI"] = 100 - (100 / (1 + rs))

    data.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "RSI"
    ] = 100

    data.loc[
        (avg_gain == 0) & (avg_loss > 0),
        "RSI"
    ] = 0

    # -------------------------------------------------
    # MACD - NORMALIZED
    # -------------------------------------------------

    ema12 = close.ewm(
        span=12,
        adjust=False
    ).mean()

    ema26 = close.ewm(
        span=26,
        adjust=False
    ).mean()

    raw_macd = ema12 - ema26

    # Divide MACD by closing price so that
    # different stock price levels are comparable.
    data["MACD"] = raw_macd / close

    data["MACD_Signal"] = data["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    data["MACD_Histogram"] = (
        data["MACD"] - data["MACD_Signal"]
    )

    # -------------------------------------------------
    # HISTORICAL VOLATILITY
    # -------------------------------------------------

    daily_returns = close.pct_change()

    data["Historical_Volatility"] = (
        daily_returns
        .rolling(window=20)
        .std()
        * np.sqrt(252)
        * 100
    )

    # -------------------------------------------------
    # VOLUME RATIO
    # -------------------------------------------------

    average_volume = volume.rolling(
        window=20
    ).mean()

    data["Volume_Ratio"] = (
        volume / average_volume.replace(0, np.nan)
    )

    return data


# =====================================================
# DOWNLOAD DATA AND CREATE TARGET LABELS
# =====================================================

def prepare_stock_data(symbol):
    """Load raw OHLCV from a Yahoo Finance CSV and create features/labels."""
    safe_symbol = symbol.replace("^", "").replace(".", "_")
    csv_path = RAW_DATA_DIR / f"{safe_symbol}.csv"

    if not csv_path.exists():
        print(f"Missing CSV for {symbol}: {csv_path}")
        print("Run: python download_yahoo_csv.py")
        return None

    print(f"Loading {symbol} from {csv_path}...")
    data = pd.read_csv(csv_path, parse_dates=["Date"], index_col="Date")
    data = data.sort_index()
    data = data[~data.index.duplicated(keep="last")]

    required = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"{symbol} CSV missing columns: {missing}")

    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=required)
    valid = (
        (data["Open"] > 0) & (data["High"] > 0) &
        (data["Low"] > 0) & (data["Close"] > 0) &
        (data["Volume"] >= 0) &
        (data["High"] >= data[["Open", "Close", "Low"]].max(axis=1)) &
        (data["Low"] <= data[["Open", "Close", "High"]].min(axis=1))
    )
    data = data.loc[valid].copy()

    if len(data) < 250 + HORIZON:
        print(f"Insufficient history for {symbol}: {len(data)} rows")
        return None

    data = calculate_features(data)
    future_return = data["Close"].shift(-HORIZON) / data["Close"] - 1
    data["Target"] = np.select(
        [future_return < DOWNWARD_THRESHOLD,
         future_return > UPWARD_THRESHOLD],
        [0, 2],
        default=1
    )

    # Final HORIZON rows have no observable future label.
    data = data.iloc[:-HORIZON].copy()
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=FEATURES + ["Target"])
    if data.empty:
        return None

    data["Target"] = data["Target"].astype(int)
    data["Symbol"] = symbol
    return data


def collect_training_data():

    datasets = []

    for symbol in STOCKS:

        try:

            stock_data = prepare_stock_data(symbol)

            if stock_data is not None and not stock_data.empty:

                datasets.append(stock_data)

                print(
                    f"{symbol}: "
                    f"{len(stock_data)} records collected"
                )

        except Exception as error:

            print(
                f"Error processing {symbol}: {error}"
            )

    if not datasets:

        raise RuntimeError(
            "No training data downloaded. "
            "Check internet connection and Yahoo Finance."
        )

    combined = pd.concat(
        datasets,
        axis=0
    ).sort_index()

    return combined


# =====================================================
# DISPLAY CLASS DISTRIBUTION
# =====================================================

def display_class_distribution(data):

    print("\n===================================")
    print("CLASS DISTRIBUTION")
    print("===================================")

    distribution = data["Target"].value_counts(
        normalize=True
    ).sort_index()

    counts = data["Target"].value_counts().sort_index()

    for label in [0, 1, 2]:

        count = counts.get(label, 0)

        percentage = distribution.get(label, 0) * 100

        print(
            f"{CLASS_NAMES[label]}: "
            f"{count} ({percentage:.2f}%)"
        )


# =====================================================
# CHRONOLOGICAL TRAIN / TEST SPLIT
# =====================================================

def chronological_split(data):

    unique_dates = sorted(
        data.index.unique()
    )

    if len(unique_dates) <= HORIZON + 1:

        raise RuntimeError(
            "Not enough dates for chronological splitting."
        )

    split_position = int(
        len(unique_dates) * 0.80
    )

    split_date = unique_dates[split_position]

    # Purge five dates immediately before the test period.
    # This prevents training labels from using prices
    # belonging to the test period.

    purge_dates = unique_dates[
        max(0, split_position - HORIZON):
        split_position
    ]

    train_data = data[
        (data.index < split_date)
        & (~data.index.isin(purge_dates))
    ].copy()

    test_data = data[
        data.index >= split_date
    ].copy()

    if train_data.empty or test_data.empty:

        raise RuntimeError(
            "Training or testing dataset is empty."
        )

    return train_data, test_data, split_date


# =====================================================
# TRAIN RANDOM FOREST MODEL
# =====================================================

def train_model():

    print("\n===================================")
    print("TECHNICAL ANALYSIS ML TRAINING")
    print("===================================")

    # Download data
    combined = collect_training_data()

    print(
        "\nTotal training records:",
        len(combined)
    )

    display_class_distribution(combined)

    # Split data chronologically
    train_data, test_data, split_date = (
        chronological_split(combined)
    )

    X_train = train_data[FEATURES]
    y_train = train_data["Target"]

    X_test = test_data[FEATURES]
    y_test = test_data["Target"]

    print("\n===================================")
    print("DATASET SPLIT")
    print("===================================")

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Testing starts:", split_date)

    if y_train.nunique() < 3:

        raise RuntimeError(
            "Training data does not contain all three classes."
        )

    if y_test.nunique() < 2:

        raise RuntimeError(
            "Testing data has insufficient class variety."
        )

    # -------------------------------------------------
    # MAJORITY CLASS BASELINE
    # -------------------------------------------------

    baseline_accuracy = y_test.value_counts(
        normalize=True
    ).max()

    print(
        "\nMajority-class baseline:",
        round(baseline_accuracy * 100, 2),
        "%"
    )

    # -------------------------------------------------
    # RANDOM FOREST
    # -------------------------------------------------

    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        min_samples_split=10,
        min_samples_leaf=4,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining Random Forest model...")

    model.fit(
        X_train,
        y_train
    )

    # -------------------------------------------------
    # EVALUATION
    # -------------------------------------------------

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    print("\n===================================")
    print("MODEL EVALUATION")
    print("===================================")

    print(
        "Model Accuracy:",
        round(accuracy * 100, 2),
        "%"
    )

    print(
        "Majority Baseline:",
        round(baseline_accuracy * 100, 2),
        "%"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1, 2],
            target_names=[
                "Downward",
                "Sideways",
                "Upward"
            ],
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1, 2]
        )
    )

    # -------------------------------------------------
    # FEATURE IMPORTANCE
    # -------------------------------------------------

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nFeature Importance:")

    print(importance.to_string(index=False))

    # -------------------------------------------------
    # SAVE MODEL
    # -------------------------------------------------

    model_path = os.path.join(
        MODEL_DIR,
        "technical_random_forest_csv_candidate.joblib"
    )

    joblib.dump(
        model,
        model_path
    )

    # -------------------------------------------------
    # SAVE METADATA
    # -------------------------------------------------

    metadata = {

        "model": "RandomForestClassifier",

        "features": FEATURES,

        "classes": {
            "0": "Downward",
            "1": "Sideways",
            "2": "Upward"
        },

        "prediction_horizon_trading_days": HORIZON,

        "upward_threshold": UPWARD_THRESHOLD,

        "downward_threshold": DOWNWARD_THRESHOLD,

        "accuracy": float(accuracy),

        "majority_baseline_accuracy": float(
            baseline_accuracy
        ),

        "training_records": int(len(X_train)),

        "testing_records": int(len(X_test)),

        "split_date": str(split_date.date()),

        "stocks": STOCKS,
        "data_source": "Yahoo Finance CSV; auto_adjust=True",
        "raw_data_directory": str(RAW_DATA_DIR),

        "feature_importance": {
            row["Feature"]: float(row["Importance"])
            for _, row in importance.iterrows()
        }

    }

    metadata_path = os.path.join(
        MODEL_DIR,
        "technical_model_csv_candidate_metadata.json"
    )

    with open(
        metadata_path,
        "w"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    # -------------------------------------------------
    # FINAL STATUS
    # -------------------------------------------------

    print("\n===================================")
    print("TECHNICAL ML TRAINING COMPLETED")
    print("===================================")

    print("Model saved:", model_path)

    print("Metadata saved:", metadata_path)

    if accuracy > baseline_accuracy:

        print(
            "\nModel accuracy is above the "
            "majority-class baseline."
        )

    else:

        print(
            "\nWARNING: Model accuracy is not "
            "above the majority-class baseline."
        )

        print(
            "Do not treat its predictions as reliable."
        )


# =====================================================
# PROGRAM ENTRY POINT
# =====================================================

if __name__ == "__main__":

    try:

        train_model()

    except Exception as error:

        print("\nTRAINING FAILED")
        print("Reason:", error)
