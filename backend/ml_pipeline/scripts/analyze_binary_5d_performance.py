
import numpy as np
import pandas as pd

from pathlib import Path
from joblib import load
from sklearn.metrics import accuracy_score, f1_score


# --------------------------------------------------
# 1. Paths and configuration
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
# 2. Load data and model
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
# 3. Validate required columns
# --------------------------------------------------

required_columns = ["Date", "Symbol", "Target"]

missing_columns = [
    col for col in required_columns
    if col not in test_df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

missing_features = [
    col for col in features
    if col not in test_df.columns
]

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )


# --------------------------------------------------
# 4. Prepare data and predictions
# --------------------------------------------------

test_df["Date"] = pd.to_datetime(
    test_df["Date"],
    errors="coerce"
)

test_df = test_df.dropna(
    subset=["Date", "Symbol", "Target"]
).copy()

y_train = (
    train_df["Target"]
    .map(CLASS_MAPPING)
    .dropna()
    .astype(int)
    .to_numpy()
)

y_test = (
    test_df["Target"]
    .map(CLASS_MAPPING)
)

if y_test.isna().any():
    raise ValueError("Unknown target labels found.")

y_test = y_test.astype(int).to_numpy()

X_test = test_df[features].apply(
    pd.to_numeric,
    errors="coerce"
)

if X_test.isna().any().any():
    raise ValueError("Missing values in model features.")

test_df["Actual"] = y_test

test_df["Prediction"] = np.asarray(
    model.predict(X_test)
).reshape(-1).astype(int)

# Training-majority baseline
majority_class = int(
    pd.Series(y_train).mode().iloc[0]
)

test_df["Baseline"] = majority_class

test_df["Correct"] = (
    test_df["Actual"] == test_df["Prediction"]
)

test_df["Baseline_Correct"] = (
    test_df["Actual"] == test_df["Baseline"]
)

test_df["Month"] = (
    test_df["Date"].dt.to_period("M").astype(str)
)

test_df["Year"] = test_df["Date"].dt.year


# --------------------------------------------------
# 5. Overall performance
# --------------------------------------------------

print("\n" + "=" * 65)
print("OVERALL MODEL PERFORMANCE")
print("=" * 65)

print("Observations:", len(test_df))

print(
    "Model accuracy:",
    round(
        accuracy_score(
            test_df["Actual"],
            test_df["Prediction"]
        ),
        4
    )
)

print(
    "Baseline accuracy:",
    round(
        accuracy_score(
            test_df["Actual"],
            test_df["Baseline"]
        ),
        4
    )
)

print(
    "Model macro-F1:",
    round(
        f1_score(
            test_df["Actual"],
            test_df["Prediction"],
            average="macro",
            zero_division=0
        ),
        4
    )
)


# --------------------------------------------------
# 6. Monthly performance
# --------------------------------------------------

print("\n" + "=" * 65)
print("MONTHLY PERFORMANCE")
print("=" * 65)

monthly_results = []

for month, group in test_df.groupby("Month"):

    model_accuracy = accuracy_score(
        group["Actual"],
        group["Prediction"]
    )

    baseline_accuracy = accuracy_score(
        group["Actual"],
        group["Baseline"]
    )

    model_macro_f1 = f1_score(
        group["Actual"],
        group["Prediction"],
        average="macro",
        zero_division=0
    )

    monthly_results.append({
        "Month": month,
        "Samples": len(group),
        "Model_Accuracy": model_accuracy,
        "Baseline_Accuracy": baseline_accuracy,
        "Accuracy_Gain": (
            model_accuracy - baseline_accuracy
        ),
        "Model_Macro_F1": model_macro_f1
    })

monthly_df = pd.DataFrame(monthly_results)

monthly_df = monthly_df.sort_values("Month")

print(
    monthly_df.to_string(
        index=False,
        formatters={
            "Model_Accuracy": "{:.4f}".format,
            "Baseline_Accuracy": "{:.4f}".format,
            "Accuracy_Gain": "{:+.4f}".format,
            "Model_Macro_F1": "{:.4f}".format
        }
    )
)

monthly_path = (
    REPORT_DIR
    / "binary_5d_monthly_performance.csv"
)

monthly_df.to_csv(
    monthly_path,
    index=False
)


# --------------------------------------------------
# 7. Year-wise performance
# --------------------------------------------------

print("\n" + "=" * 65)
print("YEAR-WISE PERFORMANCE")
print("=" * 65)

yearly_results = []

for year, group in test_df.groupby("Year"):

    model_accuracy = accuracy_score(
        group["Actual"],
        group["Prediction"]
    )

    baseline_accuracy = accuracy_score(
        group["Actual"],
        group["Baseline"]
    )

    model_macro_f1 = f1_score(
        group["Actual"],
        group["Prediction"],
        average="macro",
        zero_division=0
    )

    yearly_results.append({
        "Year": year,
        "Samples": len(group),
        "Model_Accuracy": model_accuracy,
        "Baseline_Accuracy": baseline_accuracy,
        "Accuracy_Gain": (
            model_accuracy - baseline_accuracy
        ),
        "Model_Macro_F1": model_macro_f1
    })

yearly_df = pd.DataFrame(yearly_results)

print(yearly_df.to_string(index=False))


# --------------------------------------------------
# 8. Stock-wise performance
# --------------------------------------------------

print("\n" + "=" * 65)
print("STOCK-WISE PERFORMANCE")
print("=" * 65)

stock_results = []

for symbol, group in test_df.groupby("Symbol"):

    if len(group) < 20:
        continue

    model_accuracy = accuracy_score(
        group["Actual"],
        group["Prediction"]
    )

    baseline_accuracy = accuracy_score(
        group["Actual"],
        group["Baseline"]
    )

    model_macro_f1 = f1_score(
        group["Actual"],
        group["Prediction"],
        average="macro",
        zero_division=0
    )

    stock_results.append({
        "Symbol": symbol,
        "Samples": len(group),
        "Model_Accuracy": model_accuracy,
        "Baseline_Accuracy": baseline_accuracy,
        "Accuracy_Gain": (
            model_accuracy - baseline_accuracy
        ),
        "Model_Macro_F1": model_macro_f1
    })

stock_df = pd.DataFrame(stock_results)

stock_df = stock_df.sort_values(
    "Accuracy_Gain",
    ascending=False
)

print("\nTOP 10 STOCKS BY ACCURACY IMPROVEMENT")

print(
    stock_df.head(10).to_string(
        index=False,
        formatters={
            "Model_Accuracy": "{:.4f}".format,
            "Baseline_Accuracy": "{:.4f}".format,
            "Accuracy_Gain": "{:+.4f}".format,
            "Model_Macro_F1": "{:.4f}".format
        }
    )
)

print("\nBOTTOM 10 STOCKS BY ACCURACY IMPROVEMENT")

print(
    stock_df.tail(10).sort_values(
        "Accuracy_Gain"
    ).to_string(
        index=False,
        formatters={
            "Model_Accuracy": "{:.4f}".format,
            "Baseline_Accuracy": "{:.4f}".format,
            "Accuracy_Gain": "{:+.4f}".format,
            "Model_Macro_F1": "{:.4f}".format
        }
    )
)

stock_path = (
    REPORT_DIR
    / "binary_5d_stock_wise_performance.csv"
)

stock_df.to_csv(
    stock_path,
    index=False
)


# --------------------------------------------------
# 9. Prediction class performance
# --------------------------------------------------

print("\n" + "=" * 65)
print("CLASS-WISE PERFORMANCE")
print("=" * 65)

for class_id, class_name in [
    (0, "Downward"),
    (1, "Upward")
]:

    actual_mask = (
        test_df["Actual"].to_numpy() == class_id
    )

    predicted_mask = (
        test_df["Prediction"].to_numpy() == class_id
    )

    true_positive = np.sum(
        actual_mask & predicted_mask
    )

    false_negative = np.sum(
        actual_mask & ~predicted_mask
    )

    false_positive = np.sum(
        ~actual_mask & predicted_mask
    )

    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive > 0
        else 0
    )

    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative > 0
        else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall > 0
        else 0
    )

    print(f"\n{class_name}")
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))


# --------------------------------------------------
# 10. Save yearly report
# --------------------------------------------------

yearly_path = (
    REPORT_DIR
    / "binary_5d_yearly_performance.csv"
)

yearly_df.to_csv(
    yearly_path,
    index=False
)


# --------------------------------------------------
# 11. Completion
# --------------------------------------------------

print("\n" + "=" * 65)
print("ANALYSIS COMPLETED")
print("=" * 65)

print("Monthly report:", monthly_path)
print("Yearly report:", yearly_path)
print("Stock-wise report:", stock_path)

print("\nNo existing production model was modified.")
