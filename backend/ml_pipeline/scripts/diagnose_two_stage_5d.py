
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

BASE_DIR = Path(__file__).resolve().parents[2]

VOL_DIR = (
    BASE_DIR / "ml_pipeline/data/processed"
    / "volatility_experiment"
)

BINARY_DIR = (
    BASE_DIR / "ml_pipeline/data/processed"
    / "binary_direction_experiment"
)

MODEL_DIR = BASE_DIR / "ml_pipeline/models"

STAGE1_PATH = (
    MODEL_DIR / "two_stage_candidates"
    / "stage1_movement_5d_catboost.joblib"
)

STAGE2_PATH = (
    MODEL_DIR / "binary_direction_candidates"
    / "binary_5d_CatBoost_regime_candidate.joblib"
)

MOVEMENT_THRESHOLD = 0.47
DIRECTION_THRESHOLD = 0.50


def add_regime_features(df, low_cutoff, high_cutoff):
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


def print_metrics(name, actual, predicted, labels=None):
    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    print(f"Observations: {len(actual)}")
    print(f"Accuracy: {accuracy_score(actual, predicted):.4f}")
    print(
        "Macro-F1: "
        f"{f1_score(actual, predicted, average='macro', zero_division=0):.4f}"
    )
    print(
        "Balanced accuracy: "
        f"{balanced_accuracy_score(actual, predicted):.4f}"
    )

    if labels is not None:
        print("\nClassification report:")
        print(
            classification_report(
                actual,
                predicted,
                labels=labels,
                zero_division=0,
            )
        )

        print("Confusion matrix:")
        print(confusion_matrix(actual, predicted, labels=labels))


# --------------------------------------------------
# LOAD DATA AND MODELS
# --------------------------------------------------

print("Loading validation data...")

df = pd.read_csv(VOL_DIR / "validation_5d.csv")

print("Loading Stage 2 training data for regime cutoffs...")

stage2_train = pd.read_csv(
    BINARY_DIR / "train_5d.csv"
)

print("Loading models...")

stage1_package = joblib.load(STAGE1_PATH)
stage2_package = joblib.load(STAGE2_PATH)

stage1 = stage1_package["model"]
stage2 = stage2_package["model"]

stage1_features = stage1_package["features"]
stage2_features = stage2_package["features"]

# --------------------------------------------------
# TARGET MAPPING
# --------------------------------------------------

target_mapping = {
    "Downward": 0,
    "Sideways": 1,
    "Upward": 2,
}

if not set(df["Target"].unique()).issubset(target_mapping):
    raise ValueError(
        f"Unexpected target labels: {df['Target'].unique()}"
    )

y_three = df["Target"].map(target_mapping).astype(int).to_numpy()

# Stage 1: 0 = Sideways, 1 = Significant Movement
y_movement = (y_three != 1).astype(int)

# Stage 2: 0 = Downward, 1 = Upward
significant_mask = y_three != 1
y_direction = (y_three[significant_mask] == 2).astype(int)

# --------------------------------------------------
# STAGE 1 PREDICTIONS
# --------------------------------------------------

print("\nGenerating Stage 1 predictions...")

stage1_classes = list(stage1.classes_)

if 1 not in stage1_classes:
    raise ValueError(
        f"Expected Stage 1 class 1 for significant movement. "
        f"Found: {stage1_classes}"
    )

stage1_probability = stage1.predict_proba(
    df[stage1_features]
)[:, stage1_classes.index(1)]

stage1_prediction = (
    stage1_probability >= MOVEMENT_THRESHOLD
).astype(int)

print_metrics(
    "STAGE 1: MOVEMENT DETECTION",
    y_movement,
    stage1_prediction,
    labels=[0, 1],
)

# --------------------------------------------------
# STAGE 2 PREDICTIONS
# Evaluate ONLY actual significant movements.
# --------------------------------------------------

print("\nGenerating Stage 2 predictions...")

low_cutoff = stage2_train[
    "Historical_Volatility"
].quantile(0.33)

high_cutoff = stage2_train[
    "Historical_Volatility"
].quantile(0.67)

df_regime = add_regime_features(
    df,
    low_cutoff,
    high_cutoff,
)

stage2_classes = list(stage2.classes_)

if 1 not in stage2_classes:
    raise ValueError(
        f"Expected Stage 2 class 1 for Upward. "
        f"Found: {stage2_classes}"
    )

stage2_probability = stage2.predict_proba(
    df_regime.loc[significant_mask, stage2_features]
)[:, stage2_classes.index(1)]

stage2_prediction = (
    stage2_probability >= DIRECTION_THRESHOLD
).astype(int)

print_metrics(
    "STAGE 2: DIRECTION ON ACTUAL SIGNIFICANT MOVEMENTS",
    y_direction,
    stage2_prediction,
    labels=[0, 1],
)

# --------------------------------------------------
# STAGE 2 ON CORRECTLY ROUTED OBSERVATIONS
# --------------------------------------------------

correctly_routed = significant_mask & (
    stage1_prediction == 1
)

routed_direction_actual = (
    y_three[correctly_routed] == 2
).astype(int)

routed_direction_probability = stage2.predict_proba(
    df_regime.loc[correctly_routed, stage2_features]
)[:, stage2_classes.index(1)]

routed_direction_prediction = (
    routed_direction_probability >= DIRECTION_THRESHOLD
).astype(int)

print_metrics(
    "STAGE 2: DIRECTION ON CORRECTLY ROUTED MOVEMENTS",
    routed_direction_actual,
    routed_direction_prediction,
    labels=[0, 1],
)

# --------------------------------------------------
# COMBINED THREE-CLASS PREDICTIONS
# --------------------------------------------------

combined_prediction = np.ones(len(df), dtype=int)

significant_prediction = stage1_prediction == 1

all_upward_probability = stage2.predict_proba(
    df_regime[stage2_features]
)[:, stage2_classes.index(1)]

combined_prediction[
    significant_prediction
    & (all_upward_probability < DIRECTION_THRESHOLD)
] = 0

combined_prediction[
    significant_prediction
    & (all_upward_probability >= DIRECTION_THRESHOLD)
] = 2

print_metrics(
    "COMBINED TWO-STAGE THREE-CLASS MODEL",
    y_three,
    combined_prediction,
    labels=[0, 1, 2],
)

# --------------------------------------------------
# ROUTING DIAGNOSTICS
# --------------------------------------------------

print("\n" + "=" * 65)
print("STAGE 1 ROUTING DIAGNOSTICS")
print("=" * 65)

actual_sideways = y_three == 1
actual_significant = y_three != 1

print(
    "Actual sideways observations:",
    int(actual_sideways.sum()),
)

print(
    "Actual significant observations:",
    int(actual_significant.sum()),
)

print(
    "Correctly identified significant:",
    int((significant_mask & significant_prediction).sum()),
)

print(
    "Significant movements incorrectly routed to sideways:",
    int((significant_mask & ~significant_prediction).sum()),
)

print(
    "Sideways incorrectly routed to Stage 2:",
    int((actual_sideways & significant_prediction).sum()),
)

print(
    "Total routed to Stage 2:",
    int(significant_prediction.sum()),
)

print("\nDiagnostic completed.")
print("Only validation data was used.")
