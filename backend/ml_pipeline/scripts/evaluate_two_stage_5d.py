
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

VOL_DATA_DIR = (
    BASE_DIR / "ml_pipeline" / "data" / "processed"
    / "volatility_experiment"
)

BINARY_DATA_DIR = (
    BASE_DIR / "ml_pipeline" / "data" / "processed"
    / "binary_direction_experiment"
)

MODEL_DIR = BASE_DIR / "ml_pipeline" / "models"
TWO_STAGE_DIR = MODEL_DIR / "two_stage_candidates"

REPORT_DIR = BASE_DIR / "ml_pipeline" / "data" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

STAGE1_PATH = (
    TWO_STAGE_DIR / "stage1_movement_5d_catboost.joblib"
)

STAGE2_PATH = (
    MODEL_DIR / "binary_direction_candidates"
    / "binary_5d_CatBoost_regime_candidate.joblib"
)

# --------------------------------------------------
# LOAD DATA AND MODELS
# --------------------------------------------------

print("Loading validation dataset...")

validation_df = pd.read_csv(
    VOL_DATA_DIR / "validation_5d.csv"
)

print("Loading original Stage 2 training dataset...")

stage2_train_df = pd.read_csv(
    BINARY_DATA_DIR / "train_5d.csv"
)

print("Loading Stage 1 and Stage 2 models...")

stage1_package = joblib.load(STAGE1_PATH)
stage2_package = joblib.load(STAGE2_PATH)

stage1_model = stage1_package["model"]
stage1_features = stage1_package["features"]

stage2_model = stage2_package["model"]
stage2_features = stage2_package["features"]

# --------------------------------------------------
# RECREATE STAGE 2 REGIME FEATURES
# IMPORTANT: Use exact Stage 2 training cutoffs.
# --------------------------------------------------

low_cutoff = stage2_train_df[
    "Historical_Volatility"
].quantile(0.33)

high_cutoff = stage2_train_df[
    "Historical_Volatility"
].quantile(0.67)

print("\nStage 2 regime cutoffs:")
print("Low volatility:", low_cutoff)
print("High volatility:", high_cutoff)

def add_regime_features(df):
    df = df.copy()

    df["REGIME_LOW_VOL"] = (
        df["Historical_Volatility"] <= low_cutoff
    ).astype(int)

    df["REGIME_HIGH_VOL"] = (
        df["Historical_Volatility"] >= high_cutoff
    ).astype(int)

    df["REGIME_POSITIVE_NIFTY"] = (
        df["NIFTY_Return_5D"] > 0
    ).astype(int)

    df["REGIME_NEGATIVE_NIFTY"] = (
        df["NIFTY_Return_5D"] < 0
    ).astype(int)

    df["VOL_NIFTY_INTERACTION"] = (
        df["Historical_Volatility"]
        * df["NIFTY_Return_5D"]
    )

    df["ABS_NIFTY_TREND"] = (
        df["NIFTY_Return_5D"].abs()
    )

    df["VOLATILITY_TREND_STRENGTH"] = (
        df["Historical_Volatility"]
        * df["ABS_NIFTY_TREND"]
    )

    return df


validation_features_df = add_regime_features(validation_df)

# --------------------------------------------------
# CHECK FEATURES
# --------------------------------------------------

missing_stage1 = [
    feature for feature in stage1_features
    if feature not in validation_features_df.columns
]

missing_stage2 = [
    feature for feature in stage2_features
    if feature not in validation_features_df.columns
]

if missing_stage1:
    raise ValueError(
        f"Missing Stage 1 features: {missing_stage1}"
    )

if missing_stage2:
    raise ValueError(
        f"Missing Stage 2 features: {missing_stage2}"
    )

X_stage1 = validation_features_df[
    stage1_features
]

X_stage2 = validation_features_df[
    stage2_features
]

# --------------------------------------------------
# STAGE 1: MOVEMENT PROBABILITY
# --------------------------------------------------

print("\nGenerating Stage 1 predictions...")

stage1_classes = list(stage1_model.classes_)

if 1 not in stage1_classes:
    raise ValueError(
        f"Stage 1 significant-movement class not found: "
        f"{stage1_classes}"
    )

movement_index = stage1_classes.index(1)

movement_probability = stage1_model.predict_proba(
    X_stage1
)[:, movement_index]

# --------------------------------------------------
# STAGE 2: DIRECTION PROBABILITY
# --------------------------------------------------

print("Generating Stage 2 predictions...")

stage2_classes = list(stage2_model.classes_)

if 1 not in stage2_classes:
    raise ValueError(
        f"Stage 2 upward class not found: {stage2_classes}"
    )

upward_index = stage2_classes.index(1)

upward_probability = stage2_model.predict_proba(
    X_stage2
)[:, upward_index]

# --------------------------------------------------
# ACTUAL THREE-CLASS TARGET
# --------------------------------------------------

target_mapping = {
    "Downward": 0,
    "Sideways": 1,
    "Upward": 2,
}

y_true = (
    validation_df["Target"]
    .map(target_mapping)
)

if y_true.isna().any():
    raise ValueError(
        "Unknown target labels found in validation data."
    )

y_true = y_true.astype(int).to_numpy()

# --------------------------------------------------
# TWO-STAGE PREDICTION
# --------------------------------------------------

def predict_two_stage(
    movement_prob,
    upward_prob,
    movement_threshold,
    direction_threshold=0.50,
):
    predictions = np.full(
        len(movement_prob),
        1,
        dtype=int,
    )

    significant = (
        movement_prob >= movement_threshold
    )

    upward = (
        upward_prob >= direction_threshold
    )

    predictions[significant & (~upward)] = 0
    predictions[significant & upward] = 2

    return predictions


def calculate_metrics(y_true, predictions):
    return {
        "accuracy": accuracy_score(
            y_true, predictions
        ),
        "macro_f1": f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
    }


# --------------------------------------------------
# BASELINE
# --------------------------------------------------

majority_class = pd.Series(
    y_true
).value_counts().idxmax()

baseline_predictions = np.full(
    len(y_true),
    majority_class,
    dtype=int,
)

baseline_metrics = calculate_metrics(
    y_true,
    baseline_predictions,
)

# --------------------------------------------------
# THRESHOLD SEARCH USING VALIDATION ONLY
# --------------------------------------------------

print("\nSearching Stage 1 movement thresholds...")

threshold_results = []

for threshold in np.arange(
    0.30, 0.701, 0.01
):
    predictions = predict_two_stage(
        movement_probability,
        upward_probability,
        movement_threshold=round(threshold, 2),
    )

    metrics = calculate_metrics(
        y_true,
        predictions,
    )

    threshold_results.append({
        "threshold": round(threshold, 2),
        **metrics,
    })

results_df = pd.DataFrame(threshold_results)

# Select best macro-F1; use balanced accuracy
# as the tie-breaker.
results_df = results_df.sort_values(
    by=[
        "macro_f1",
        "balanced_accuracy",
    ],
    ascending=False,
)

best_result = results_df.iloc[0]

best_threshold = float(
    best_result["threshold"]
)

# --------------------------------------------------
# FINAL VALIDATION METRICS
# --------------------------------------------------

final_predictions = predict_two_stage(
    movement_probability,
    upward_probability,
    movement_threshold=best_threshold,
)

final_metrics = calculate_metrics(
    y_true,
    final_predictions,
)

print("\n" + "=" * 65)
print("TWO-STAGE VALIDATION RESULTS - 5 DAYS")
print("=" * 65)

print(f"Selected movement threshold: {best_threshold:.2f}")

print("\nAccuracy:")
print(f"Two-stage model: {final_metrics['accuracy']:.4f}")
print(f"Majority baseline: {baseline_metrics['accuracy']:.4f}")

print("\nMacro-F1:")
print(f"Two-stage model: {final_metrics['macro_f1']:.4f}")
print(f"Majority baseline: {baseline_metrics['macro_f1']:.4f}")

print("\nBalanced accuracy:")
print(
    f"Two-stage model: "
    f"{final_metrics['balanced_accuracy']:.4f}"
)

print(
    f"Majority baseline: "
    f"{baseline_metrics['balanced_accuracy']:.4f}"
)

print("\nClassification report:")

print(
    classification_report(
        y_true,
        final_predictions,
        labels=[0, 1, 2],
        target_names=[
            "Downward",
            "Sideways",
            "Upward",
        ],
        zero_division=0,
    )
)

print("Confusion matrix:")
print(
    confusion_matrix(
        y_true,
        final_predictions,
        labels=[0, 1, 2],
    )
)

# --------------------------------------------------
# SAVE VALIDATION REPORTS
# --------------------------------------------------

threshold_file = (
    REPORT_DIR / "two_stage_5d_validation_thresholds.csv"
)

summary_file = (
    REPORT_DIR / "two_stage_5d_validation_summary.json"
)

results_df.to_csv(
    threshold_file,
    index=False,
)

summary = {
    "horizon": "5d",
    "selected_movement_threshold": best_threshold,
    "direction_threshold": 0.50,
    "two_stage_metrics": final_metrics,
    "majority_baseline_metrics": baseline_metrics,
    "stage2_low_volatility_cutoff": float(low_cutoff),
    "stage2_high_volatility_cutoff": float(high_cutoff),
    "validation_observations": int(len(y_true)),
    "test_data_used": False,
}

with open(
    summary_file,
    "w",
    encoding="utf-8",
) as file:
    json.dump(
        summary,
        file,
        indent=4,
    )

print("\nReports saved:")
print(threshold_file)
print(summary_file)

print("\nTwo-stage validation completed.")
print("Test dataset was not used.")
