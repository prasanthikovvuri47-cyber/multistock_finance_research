
import numpy as np
import pandas as pd

from pathlib import Path
from joblib import load
from sklearn.metrics import accuracy_score, f1_score


# --------------------------------------------------
# 1. Paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    BASE_DIR
    / "ml_pipeline"
    / "data"
    / "processed"
    / "binary_direction_experiment"
)

MODEL_PATH = (
    BASE_DIR
    / "ml_pipeline"
    / "models"
    / "binary_direction_candidates"
    / "binary_5d_CatBoost.joblib"
)

TRAIN_PATH = DATA_DIR / "train_5d.csv"
TEST_PATH = DATA_DIR / "test_5d.csv"

REPORT_DIR = (
    BASE_DIR
    / "ml_pipeline"
    / "data"
    / "reports"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_MAPPING = {
    "Downward": 0,
    "Upward": 1
}


# --------------------------------------------------
# 2. Load files
# --------------------------------------------------

print("Loading training data...")
train_df = pd.read_csv(TRAIN_PATH)

print("Loading test data...")
test_df = pd.read_csv(TEST_PATH)

print("Loading CatBoost model...")
package = load(MODEL_PATH)

model = package["model"]
features = package["features"]


# --------------------------------------------------
# 3. Check required columns
# --------------------------------------------------

required = [
    "Date",
    "Symbol",
    "Target",
    "Historical_Volatility",
    "NIFTY_Return_20D"
]

for column in required:
    if column not in train_df.columns:
        raise ValueError(
            f"Missing training column: {column}"
        )

    if column not in test_df.columns:
        raise ValueError(
            f"Missing test column: {column}"
        )

missing_features = [
    feature for feature in features
    if feature not in test_df.columns
]

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )


# --------------------------------------------------
# 4. Prepare data
# --------------------------------------------------

train_df["Date"] = pd.to_datetime(
    train_df["Date"],
    errors="coerce"
)

test_df["Date"] = pd.to_datetime(
    test_df["Date"],
    errors="coerce"
)

train_df["Target"] = train_df["Target"].map(
    CLASS_MAPPING
)

test_df["Target"] = test_df["Target"].map(
    CLASS_MAPPING
)

train_df = train_df.dropna(
    subset=[
        "Target",
        "Historical_Volatility",
        "NIFTY_Return_20D"
    ]
).copy()

test_df = test_df.dropna(
    subset=[
        "Date",
        "Symbol",
        "Target",
        "Historical_Volatility",
        "NIFTY_Return_20D"
    ]
).copy()

train_df["Target"] = train_df["Target"].astype(int)
test_df["Target"] = test_df["Target"].astype(int)

X_test = test_df[features].apply(
    pd.to_numeric,
    errors="coerce"
)

if X_test.isna().any().any():
    raise ValueError(
        "Missing or non-numeric model feature values."
    )

y_test = test_df["Target"].to_numpy()

y_train = train_df["Target"].to_numpy()

test_df["Prediction"] = np.asarray(
    model.predict(X_test)
).reshape(-1).astype(int)

majority_class = int(
    pd.Series(y_train).mode().iloc[0]
)

test_df["Baseline"] = majority_class


# --------------------------------------------------
# 5. Define volatility regimes
# --------------------------------------------------

# Cutoffs are calculated using training data only.
volatility_low = train_df[
    "Historical_Volatility"
].quantile(0.33)

volatility_high = train_df[
    "Historical_Volatility"
].quantile(0.67)

print("\nTraining volatility cutoffs:")
print("Low cutoff:", volatility_low)
print("High cutoff:", volatility_high)

test_df["Volatility_Regime"] = np.select(
    [
        test_df["Historical_Volatility"] <= volatility_low,
        test_df["Historical_Volatility"] >= volatility_high
    ],
    [
        "Low Volatility",
        "High Volatility"
    ],
    default="Medium Volatility"
)


# --------------------------------------------------
# 6. Define market trend regimes
# --------------------------------------------------

test_df["Market_Regime"] = np.where(
    test_df["NIFTY_Return_20D"] > 0,
    "Positive NIFTY Trend",
    np.where(
        test_df["NIFTY_Return_20D"] < 0,
        "Negative NIFTY Trend",
        "Flat NIFTY Trend"
    )
)


# --------------------------------------------------
# 7. Performance calculation function
# --------------------------------------------------

def calculate_metrics(group):

    actual = group["Target"].to_numpy()

    predictions = group["Prediction"].to_numpy()

    baseline = group["Baseline"].to_numpy()

    model_accuracy = accuracy_score(
        actual,
        predictions
    )

    baseline_accuracy = accuracy_score(
        actual,
        baseline
    )

    model_f1 = f1_score(
        actual,
        predictions,
        average="macro",
        zero_division=0
    )

    baseline_f1 = f1_score(
        actual,
        baseline,
        average="macro",
        zero_division=0
    )

    return {
        "Samples": len(group),
        "Model_Accuracy": model_accuracy,
        "Baseline_Accuracy": baseline_accuracy,
        "Accuracy_Gain": (
            model_accuracy - baseline_accuracy
        ),
        "Model_Macro_F1": model_f1,
        "Baseline_Macro_F1": baseline_f1
    }


# --------------------------------------------------
# 8. Volatility regime analysis
# --------------------------------------------------

print("\n" + "=" * 65)
print("VOLATILITY REGIME PERFORMANCE")
print("=" * 65)

volatility_results = []

for regime, group in test_df.groupby(
    "Volatility_Regime",
    observed=True
):

    result = calculate_metrics(group)

    result["Volatility_Regime"] = regime

    volatility_results.append(result)

volatility_df = pd.DataFrame(
    volatility_results
)

print(
    volatility_df[
        [
            "Volatility_Regime",
            "Samples",
            "Model_Accuracy",
            "Baseline_Accuracy",
            "Accuracy_Gain",
            "Model_Macro_F1"
        ]
    ].to_string(index=False)
)

volatility_df.to_csv(
    REPORT_DIR / "binary_5d_volatility_regimes.csv",
    index=False
)


# --------------------------------------------------
# 9. Market trend analysis
# --------------------------------------------------

print("\n" + "=" * 65)
print("NIFTY MARKET TREND PERFORMANCE")
print("=" * 65)

trend_results = []

for regime, group in test_df.groupby(
    "Market_Regime",
    observed=True
):

    result = calculate_metrics(group)

    result["Market_Regime"] = regime

    trend_results.append(result)

trend_df = pd.DataFrame(trend_results)

print(
    trend_df[
        [
            "Market_Regime",
            "Samples",
            "Model_Accuracy",
            "Baseline_Accuracy",
            "Accuracy_Gain",
            "Model_Macro_F1"
        ]
    ].to_string(index=False)
)

trend_df.to_csv(
    REPORT_DIR / "binary_5d_market_trends.csv",
    index=False
)


# --------------------------------------------------
# 10. Combined regime analysis
# --------------------------------------------------

print("\n" + "=" * 65)
print("COMBINED VOLATILITY AND MARKET REGIMES")
print("=" * 65)

combined_results = []

for (volatility, trend), group in test_df.groupby(
    ["Volatility_Regime", "Market_Regime"],
    observed=True
):

    result = calculate_metrics(group)

    result["Volatility_Regime"] = volatility
    result["Market_Regime"] = trend

    combined_results.append(result)

combined_df = pd.DataFrame(
    combined_results
)

combined_df = combined_df.sort_values(
    "Accuracy_Gain",
    ascending=False
)

print(
    combined_df.to_string(
        index=False,
        formatters={
            "Model_Accuracy": "{:.4f}".format,
            "Baseline_Accuracy": "{:.4f}".format,
            "Accuracy_Gain": "{:+.4f}".format,
            "Model_Macro_F1": "{:.4f}".format
        }
    )
)

combined_df.to_csv(
    REPORT_DIR / "binary_5d_combined_regimes.csv",
    index=False
)


# --------------------------------------------------
# 11. Year-wise regime analysis
# --------------------------------------------------

print("\n" + "=" * 65)
print("YEAR-WISE REGIME PERFORMANCE")
print("=" * 65)

test_df["Year"] = test_df["Date"].dt.year

year_results = []

for (year, regime), group in test_df.groupby(
    ["Year", "Volatility_Regime"],
    observed=True
):

    result = calculate_metrics(group)

    result["Year"] = year
    result["Volatility_Regime"] = regime

    year_results.append(result)

year_df = pd.DataFrame(year_results)

print(
    year_df[
        [
            "Year",
            "Volatility_Regime",
            "Samples",
            "Model_Accuracy",
            "Baseline_Accuracy",
            "Accuracy_Gain",
            "Model_Macro_F1"
        ]
    ].to_string(index=False)
)

year_df.to_csv(
    REPORT_DIR / "binary_5d_yearly_regimes.csv",
    index=False
)


# --------------------------------------------------
# 12. Final summary
# --------------------------------------------------

print("\n" + "=" * 65)
print("ANALYSIS COMPLETED")
print("=" * 65)

print(
    "Volatility report:",
    REPORT_DIR / "binary_5d_volatility_regimes.csv"
)

print(
    "Market trend report:",
    REPORT_DIR / "binary_5d_market_trends.csv"
)

print(
    "Combined regime report:",
    REPORT_DIR / "binary_5d_combined_regimes.csv"
)

print(
    "Year-wise regime report:",
    REPORT_DIR / "binary_5d_yearly_regimes.csv"
)

print("\nExisting production model was not modified.")
