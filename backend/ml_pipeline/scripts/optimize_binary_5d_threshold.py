
import json
import numpy as np
import pandas as pd

from pathlib import Path
from joblib import load
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)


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
    / "binary_5d_CatBoost_regime_candidate.joblib"
)

TRAIN_PATH = DATA_DIR / "train_5d.csv"
VALIDATION_PATH = DATA_DIR / "validation_5d.csv"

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
# 2. Load datasets and model
# --------------------------------------------------

print("Loading training data...")
train_df = pd.read_csv(TRAIN_PATH)

print("Loading validation data...")
validation_df = pd.read_csv(VALIDATION_PATH)

print("Loading regime-aware candidate...")
package = load(MODEL_PATH)

model = package["model"]
features = package["features"]

print("Model:", package["selected_model"])
print("Expected features:", len(features))


# --------------------------------------------------
# 3. Recreate training volatility cutoffs
# --------------------------------------------------

low_cutoff = train_df[
    "Historical_Volatility"
].quantile(0.33)

high_cutoff = train_df[
    "Historical_Volatility"
].quantile(0.67)

print("\nTraining volatility cutoffs:")
print("Low:", low_cutoff)
print("High:", high_cutoff)


# --------------------------------------------------
# 4. Recreate regime features
# --------------------------------------------------

def add_regime_features(df):

    df = df.copy()

    volatility = df["Historical_Volatility"].astype(float)

    nifty_return = df["NIFTY_Return_20D"].astype(float)

    df["REGIME_LOW_VOL"] = (
        volatility <= low_cutoff
    ).astype(int)

    df["REGIME_HIGH_VOL"] = (
        volatility >= high_cutoff
    ).astype(int)

    df["REGIME_POSITIVE_NIFTY"] = (
        nifty_return > 0
    ).astype(int)

    df["REGIME_NEGATIVE_NIFTY"] = (
        nifty_return < 0
    ).astype(int)

    df["VOL_NIFTY_INTERACTION"] = (
        volatility * nifty_return
    )

    df["ABS_NIFTY_TREND"] = np.abs(
        nifty_return
    )

    df["VOLATILITY_TREND_STRENGTH"] = (
        volatility * np.abs(nifty_return)
    )

    return df


validation_df = add_regime_features(validation_df)

print(
    "Features after engineering:",
    len(features)
)


# --------------------------------------------------
# 5. Validate and prepare data
# --------------------------------------------------

missing_features = [
    feature for feature in features
    if feature not in validation_df.columns
]

if missing_features:
    raise ValueError(
        f"Missing model features: {missing_features}"
    )

X_validation = validation_df[features].apply(
    pd.to_numeric,
    errors="coerce"
)

if X_validation.isna().any().any():
    raise ValueError(
        "Missing values in validation features."
    )

y_validation = (
    validation_df["Target"]
    .map(CLASS_MAPPING)
)

if y_validation.isna().any():
    raise ValueError("Unknown target labels.")

y_validation = y_validation.to_numpy(dtype=int)

print("Validation observations:", len(y_validation))


# --------------------------------------------------
# 6. Generate probabilities
# --------------------------------------------------

print("\nGenerating validation probabilities...")

probabilities = model.predict_proba(X_validation)

model_classes = list(model.classes_)

if 1 not in model_classes:
    raise ValueError("Upward class not found in model.")

upward_column = model_classes.index(1)

upward_probabilities = probabilities[:, upward_column]


# --------------------------------------------------
# 7. Evaluate default threshold
# --------------------------------------------------

default_predictions = (
    upward_probabilities >= 0.50
).astype(int)

default_accuracy = accuracy_score(
    y_validation,
    default_predictions
)

default_macro_f1 = f1_score(
    y_validation,
    default_predictions,
    average="macro",
    zero_division=0
)

default_balanced_accuracy = balanced_accuracy_score(
    y_validation,
    default_predictions
)

print("\n" + "=" * 65)
print("DEFAULT THRESHOLD PERFORMANCE")
print("=" * 65)

print("Threshold: 0.50")
print("Accuracy:", round(default_accuracy, 4))
print("Macro-F1:", round(default_macro_f1, 4))
print(
    "Balanced accuracy:",
    round(default_balanced_accuracy, 4)
)


# --------------------------------------------------
# 8. Evaluate multiple thresholds
# --------------------------------------------------

print("\nEvaluating thresholds...")

thresholds = np.round(
    np.arange(0.30, 0.701, 0.01),
    2
)

results = []

for threshold in thresholds:

    predictions = (
        upward_probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        y_validation,
        predictions
    )

    macro_f1 = f1_score(
        y_validation,
        predictions,
        average="macro",
        zero_division=0
    )

    balanced_accuracy = balanced_accuracy_score(
        y_validation,
        predictions
    )

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Macro_F1": macro_f1,
        "Balanced_Accuracy": balanced_accuracy,
        "Upward_Predictions": int(
            np.sum(predictions == 1)
        ),
        "Downward_Predictions": int(
            np.sum(predictions == 0)
        )
    })

results_df = pd.DataFrame(results)


# --------------------------------------------------
# 9. Select best threshold
# --------------------------------------------------

results_df = results_df.sort_values(
    by=["Macro_F1", "Balanced_Accuracy"],
    ascending=False
)

best_macro_f1 = results_df.iloc[0]["Macro_F1"]

tied_results = results_df[
    np.isclose(
        results_df["Macro_F1"],
        best_macro_f1
    )
]

best_row = tied_results.iloc[
    np.argmin(
        np.abs(
            tied_results["Threshold"].to_numpy() - 0.50
        )
    )
]

best_threshold = float(best_row["Threshold"])


# --------------------------------------------------
# 10. Display results
# --------------------------------------------------

print("\n" + "=" * 65)
print("TOP 10 VALIDATION THRESHOLDS")
print("=" * 65)

print(
    results_df.head(10).to_string(
        index=False,
        formatters={
            "Threshold": "{:.2f}".format,
            "Accuracy": "{:.4f}".format,
            "Macro_F1": "{:.4f}".format,
            "Balanced_Accuracy": "{:.4f}".format
        }
    )
)

print("\n" + "=" * 65)
print("SELECTED THRESHOLD")
print("=" * 65)

print("Best threshold:", best_threshold)
print("Accuracy:", round(best_row["Accuracy"], 4))
print("Macro-F1:", round(best_row["Macro_F1"], 4))
print(
    "Balanced accuracy:",
    round(best_row["Balanced_Accuracy"], 4)
)

print(
    "Upward predictions:",
    int(best_row["Upward_Predictions"])
)

print(
    "Downward predictions:",
    int(best_row["Downward_Predictions"])
)


# --------------------------------------------------
# 11. Save reports
# --------------------------------------------------

report_path = (
    REPORT_DIR
    / "binary_5d_threshold_comparison.csv"
)

results_df.sort_values(
    "Threshold"
).to_csv(
    report_path,
    index=False
)

threshold_path = (
    REPORT_DIR
    / "binary_5d_selected_threshold.json"
)

threshold_info = {
    "selected_threshold": best_threshold,
    "selection_metric": "validation_macro_f1",
    "validation_accuracy": float(best_row["Accuracy"]),
    "validation_macro_f1": float(best_row["Macro_F1"]),
    "validation_balanced_accuracy": float(
        best_row["Balanced_Accuracy"]
    ),
    "model": package["selected_model"],
    "horizon": 5
}

with open(threshold_path, "w") as file:
    json.dump(
        threshold_info,
        file,
        indent=4
    )


# --------------------------------------------------
# 12. Completion
# --------------------------------------------------

print("\n" + "=" * 65)
print("THRESHOLD OPTIMIZATION COMPLETED")
print("=" * 65)

print("Threshold report:", report_path)
print("Selected threshold:", threshold_path)

print("\nNo model was modified.")
print("No test data was used.")
