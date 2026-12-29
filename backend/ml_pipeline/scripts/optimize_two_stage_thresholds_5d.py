
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)

BASE = Path(__file__).resolve().parents[2]

VOL_DIR = BASE / "ml_pipeline/data/processed/volatility_experiment"
BINARY_DIR = BASE / "ml_pipeline/data/processed/binary_direction_experiment"
MODEL_DIR = BASE / "ml_pipeline/models"

stage1_package = joblib.load(
    MODEL_DIR / "two_stage_candidates/stage1_movement_5d_catboost.joblib"
)

stage2_package = joblib.load(
    MODEL_DIR / "binary_direction_candidates/binary_5d_CatBoost_regime_candidate.joblib"
)

df = pd.read_csv(VOL_DIR / "validation_5d.csv")
stage2_train = pd.read_csv(BINARY_DIR / "train_5d.csv")

stage1 = stage1_package["model"]
stage2 = stage2_package["model"]

stage1_features = stage1_package["features"]
stage2_features = stage2_package["features"]

# Recreate the exact Stage 2 training regime cutoffs.
low = stage2_train["Historical_Volatility"].quantile(0.33)
high = stage2_train["Historical_Volatility"].quantile(0.67)

def add_regime_features(data):
    data = data.copy()

    data["REGIME_LOW_VOL"] = (
        data["Historical_Volatility"] <= low
    ).astype(int)

    data["REGIME_HIGH_VOL"] = (
        data["Historical_Volatility"] >= high
    ).astype(int)

    data["REGIME_POSITIVE_NIFTY"] = (
        data["NIFTY_Return_5D"] > 0
    ).astype(int)

    data["REGIME_NEGATIVE_NIFTY"] = (
        data["NIFTY_Return_5D"] < 0
    ).astype(int)

    data["VOL_NIFTY_INTERACTION"] = (
        data["Historical_Volatility"]
        * data["NIFTY_Return_5D"]
    )

    data["ABS_NIFTY_TREND"] = (
        data["NIFTY_Return_5D"].abs()
    )

    data["VOLATILITY_TREND_STRENGTH"] = (
        data["Historical_Volatility"]
        * data["ABS_NIFTY_TREND"]
    )

    return data

df = add_regime_features(df)

mapping = {
    "Downward": 0,
    "Sideways": 1,
    "Upward": 2,
}

y_true = df["Target"].map(mapping).astype(int).to_numpy()

# Predict probabilities once; reuse them in threshold search.
stage1_classes = list(stage1.classes_)
stage2_classes = list(stage2.classes_)

p_movement = stage1.predict_proba(
    df[stage1_features]
)[:, stage1_classes.index(1)]

p_upward = stage2.predict_proba(
    df[stage2_features]
)[:, stage2_classes.index(1)]

results = []

print("Searching both thresholds...")

for movement_threshold in np.arange(0.30, 0.701, 0.01):
    movement_mask = p_movement >= movement_threshold

    for direction_threshold in np.arange(0.30, 0.701, 0.01):
        predictions = np.ones(len(df), dtype=int)

        predictions[
            movement_mask & (p_upward < direction_threshold)
        ] = 0

        predictions[
            movement_mask & (p_upward >= direction_threshold)
        ] = 2

        results.append({
            "movement_threshold": round(float(movement_threshold), 2),
            "direction_threshold": round(float(direction_threshold), 2),
            "accuracy": accuracy_score(y_true, predictions),
            "macro_f1": f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            ),
            "balanced_accuracy": balanced_accuracy_score(
                y_true,
                predictions,
            ),
        })

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    ["macro_f1", "balanced_accuracy"],
    ascending=False,
)

print("\nTOP 15 THRESHOLD COMBINATIONS")
print(results_df.head(15).to_string(index=False))

best = results_df.iloc[0]

print("\nBEST VALIDATION THRESHOLDS")
print(f"Movement threshold: {best['movement_threshold']:.2f}")
print(f"Direction threshold: {best['direction_threshold']:.2f}")
print(f"Accuracy: {best['accuracy']:.4f}")
print(f"Macro-F1: {best['macro_f1']:.4f}")
print(f"Balanced accuracy: {best['balanced_accuracy']:.4f}")

output = BASE / "ml_pipeline/data/reports"
output.mkdir(parents=True, exist_ok=True)

results_df.to_csv(
    output / "two_stage_5d_joint_threshold_results.csv",
    index=False,
)

print("\nResults saved.")
print("Validation data only; test data was not used.")
