
import numpy as np
import pandas as pd

from pathlib import Path
from joblib import load
from sklearn.metrics import accuracy_score, f1_score
from scipy.stats import binomtest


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

RANDOM_SEED = 42
BOOTSTRAP_ITERATIONS = 3000

CLASS_MAPPING = {
    "Downward": 0,
    "Upward": 1
}

CLASS_NAMES = {
    0: "Downward",
    1: "Upward"
}


# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

print("Loading training data...")
train_df = pd.read_csv(TRAIN_PATH)

print("Loading test data...")
test_df = pd.read_csv(TEST_PATH)

print("Loading CatBoost model...")
model_package = load(MODEL_PATH)


# --------------------------------------------------
# 3. Extract model and saved features
# --------------------------------------------------

if not isinstance(model_package, dict):
    raise TypeError("Expected a dictionary model package.")

model = model_package["model"]
features = model_package["features"]

print("Selected model:", model_package["selected_model"])
print("Number of model features:", len(features))


# --------------------------------------------------
# 4. Prepare labels
# --------------------------------------------------

y_train = train_df["Target"].map(CLASS_MAPPING)
y_test = test_df["Target"].map(CLASS_MAPPING)

if y_train.isna().any() or y_test.isna().any():
    raise ValueError("Unknown target labels found.")

y_train = y_train.to_numpy(dtype=int)
y_test = y_test.to_numpy(dtype=int)


# --------------------------------------------------
# 5. Prepare test features
# --------------------------------------------------

missing_features = [
    feature for feature in features
    if feature not in test_df.columns
]

if missing_features:
    raise ValueError(
        f"Missing features in test data: {missing_features}"
    )

X_test = test_df[features].copy()

# Ensure feature values are numeric.
X_test = X_test.apply(pd.to_numeric, errors="coerce")

if X_test.isna().any().any():
    raise ValueError("Missing or non-numeric test feature values found.")

# Predict using the actual CatBoost model.
y_pred = np.asarray(
    model.predict(X_test)
).reshape(-1).astype(int)

if len(y_pred) != len(y_test):
    raise ValueError("Prediction and target lengths do not match.")


# --------------------------------------------------
# 6. Correct training-majority baseline
# --------------------------------------------------

majority_class = int(
    pd.Series(y_train).mode().iloc[0]
)

baseline_pred = np.full(
    len(y_test),
    majority_class,
    dtype=int
)

print("\nTraining class distribution:")

print(
    pd.Series(y_train)
    .map(CLASS_NAMES)
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print(
    "\nBaseline predicts:",
    CLASS_NAMES[majority_class]
)


# --------------------------------------------------
# 7. Calculate metrics
# --------------------------------------------------

model_accuracy = accuracy_score(y_test, y_pred)

baseline_accuracy = accuracy_score(
    y_test,
    baseline_pred
)

model_macro_f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

baseline_macro_f1 = f1_score(
    y_test,
    baseline_pred,
    average="macro",
    zero_division=0
)

print("\n" + "=" * 55)
print("5-DAY CATBOOST VALIDATION")
print("=" * 55)

print("Test observations:", len(y_test))
print(f"Model accuracy: {model_accuracy:.4f}")
print(f"Baseline accuracy: {baseline_accuracy:.4f}")
print(f"Model macro-F1: {model_macro_f1:.4f}")
print(f"Baseline macro-F1: {baseline_macro_f1:.4f}")

print(
    f"Accuracy improvement: "
    f"{model_accuracy - baseline_accuracy:+.4f}"
)


# --------------------------------------------------
# 8. Paired exact binomial test
# --------------------------------------------------

model_correct = y_pred == y_test
baseline_correct = baseline_pred == y_test

model_only_correct = int(
    np.sum(model_correct & ~baseline_correct)
)

baseline_only_correct = int(
    np.sum(baseline_correct & ~model_correct)
)

discordant = model_only_correct + baseline_only_correct

print("\n" + "=" * 55)
print("PAIRED ACCURACY COMPARISON")
print("=" * 55)

print("Model-only correct:", model_only_correct)
print("Baseline-only correct:", baseline_only_correct)
print("Discordant observations:", discordant)

if discordant > 0:
    result = binomtest(
        model_only_correct,
        n=discordant,
        p=0.5,
        alternative="two-sided"
    )

    print("Exact paired-test p-value:", result.pvalue)
else:
    print("Exact paired-test p-value: 1.0")


# --------------------------------------------------
# 9. Date-cluster bootstrap
# --------------------------------------------------

print("\n" + "=" * 55)
print("DATE-CLUSTER BOOTSTRAP")
print("=" * 55)

if "Date" not in test_df.columns:
    raise ValueError("Date column missing from test dataset.")

bootstrap_df = pd.DataFrame({
    "Date": test_df["Date"].to_numpy(),
    "Actual": y_test,
    "Model": y_pred,
    "Baseline": baseline_pred
})

date_groups = {
    date: group
    for date, group in bootstrap_df.groupby("Date")
}

dates = np.array(list(date_groups.keys()))

rng = np.random.default_rng(RANDOM_SEED)

accuracy_differences = []
macro_f1_differences = []

for _ in range(BOOTSTRAP_ITERATIONS):

    sampled_dates = rng.choice(
        dates,
        size=len(dates),
        replace=True
    )

    sample = pd.concat(
        [date_groups[date] for date in sampled_dates],
        ignore_index=True
    )

    actual = sample["Actual"].to_numpy()
    predictions = sample["Model"].to_numpy()
    baseline = sample["Baseline"].to_numpy()

    if len(np.unique(actual)) < 2:
        continue

    accuracy_differences.append(
        accuracy_score(actual, predictions)
        - accuracy_score(actual, baseline)
    )

    macro_f1_differences.append(
        f1_score(
            actual,
            predictions,
            average="macro",
            zero_division=0
        )
        - f1_score(
            actual,
            baseline,
            average="macro",
            zero_division=0
        )
    )

if not accuracy_differences:
    raise ValueError("No valid bootstrap samples.")

accuracy_ci = np.percentile(
    accuracy_differences,
    [2.5, 97.5]
)

macro_f1_ci = np.percentile(
    macro_f1_differences,
    [2.5, 97.5]
)

print("Valid bootstrap samples:", len(accuracy_differences))
print("Accuracy difference 95% CI:", accuracy_ci)
print("Macro-F1 difference 95% CI:", macro_f1_ci)


# --------------------------------------------------
# 10. Year-wise performance
# --------------------------------------------------

print("\n" + "=" * 55)
print("YEAR-WISE MODEL PERFORMANCE")
print("=" * 55)

year_df = test_df.copy()

year_df["Date"] = pd.to_datetime(
    year_df["Date"],
    errors="coerce"
)

year_df["Actual"] = y_test
year_df["Prediction"] = y_pred
year_df["Year"] = year_df["Date"].dt.year

for year, group in year_df.groupby("Year"):

    accuracy = accuracy_score(
        group["Actual"],
        group["Prediction"]
    )

    macro_f1 = f1_score(
        group["Actual"],
        group["Prediction"],
        average="macro",
        zero_division=0
    )

    print(
        f"{int(year)} Accuracy: {accuracy:.4f} "
        f"Samples: {len(group)} "
        f"Macro-F1: {macro_f1:.4f}"
    )


# --------------------------------------------------
# 11. Final summary
# --------------------------------------------------

print("\n" + "=" * 55)
print("FINAL SUMMARY")
print("=" * 55)

if model_accuracy > baseline_accuracy:
    print("Model accuracy is higher than baseline.")
else:
    print("Model accuracy is not higher than baseline.")

if accuracy_ci[0] > 0:
    print("Bootstrap accuracy improvement is positive.")
else:
    print("Bootstrap accuracy interval includes zero.")

if macro_f1_ci[0] > 0:
    print("Bootstrap macro-F1 improvement is positive.")
else:
    print("Bootstrap macro-F1 interval includes zero.")

print("\nValidation completed successfully.")
