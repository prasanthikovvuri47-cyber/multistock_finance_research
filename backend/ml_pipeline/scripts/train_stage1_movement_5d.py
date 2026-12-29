
import numpy as np
import pandas as pd

from pathlib import Path
from joblib import dump
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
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
    / "volatility_experiment"
)

MODEL_DIR = (
    BASE_DIR
    / "ml_pipeline"
    / "models"
    / "two_stage_candidates"
)

REPORT_DIR = (
    BASE_DIR
    / "ml_pipeline"
    / "data"
    / "reports"
)

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Configuration
# --------------------------------------------------

FEATURES = [
    "Return_1D",
    "Return_5D",
    "Return_10D",
    "Return_20D",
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
    "Volume_Ratio",
    "ATR",
    "ATR_Ratio",
    "ADX",
    "Bollinger_Width",
    "Stochastic_K",
    "NIFTY_Return_1D",
    "NIFTY_Return_5D",
    "NIFTY_Return_20D",
    "BANKNIFTY_Return_1D",
    "BANKNIFTY_Return_5D",
    "India_VIX",
    "India_VIX_Change_1D",
    "India_VIX_Change_5D"
]

# Target:
# 0 = Sideways
# 1 = Significant movement (Upward or Downward)

TARGET_MAPPING = {
    "Sideways": 0,
    "Upward": 1,
    "Downward": 1
}


# --------------------------------------------------
# 3. Load datasets
# --------------------------------------------------

print("Loading training dataset...")

train_df = pd.read_csv(
    DATA_DIR / "train_5d.csv"
)

print("Loading validation dataset...")

validation_df = pd.read_csv(
    DATA_DIR / "validation_5d.csv"
)


# --------------------------------------------------
# 4. Validate columns
# --------------------------------------------------

for name, df in [
    ("Training", train_df),
    ("Validation", validation_df)
]:

    missing = [
        col for col in FEATURES + ["Target"]
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} dataset missing columns: {missing}"
        )


# --------------------------------------------------
# 5. Prepare features and targets
# --------------------------------------------------

X_train = train_df[FEATURES].apply(
    pd.to_numeric,
    errors="coerce"
)

X_validation = validation_df[FEATURES].apply(
    pd.to_numeric,
    errors="coerce"
)

if X_train.isna().any().any():
    raise ValueError("Missing values in training features.")

if X_validation.isna().any().any():
    raise ValueError("Missing values in validation features.")

y_train = train_df["Target"].map(
    TARGET_MAPPING
)

y_validation = validation_df["Target"].map(
    TARGET_MAPPING
)

if y_train.isna().any() or y_validation.isna().any():
    raise ValueError("Unknown target labels.")

y_train = y_train.to_numpy(dtype=int)
y_validation = y_validation.to_numpy(dtype=int)


# --------------------------------------------------
# 6. Display class distribution
# --------------------------------------------------

print("\nTraining class distribution:")

print(
    pd.Series(y_train)
    .map({
        0: "Sideways",
        1: "Significant Movement"
    })
    .value_counts()
)

print("\nValidation class distribution:")

print(
    pd.Series(y_validation)
    .map({
        0: "Sideways",
        1: "Significant Movement"
    })
    .value_counts()
)


# --------------------------------------------------
# 7. Train CatBoost classifier
# --------------------------------------------------

print("\nTraining Stage 1 CatBoost model...")

model = CatBoostClassifier(
    iterations=800,
    depth=6,
    learning_rate=0.03,
    loss_function="Logloss",
    eval_metric="AUC",
    random_seed=42,
    verbose=100,
    allow_writing_files=False,
    auto_class_weights="Balanced"
)

model.fit(
    X_train,
    y_train,
    eval_set=(X_validation, y_validation),
    early_stopping_rounds=100,
    verbose=100
)

print("\nTraining completed.")

print(
    "Best iteration:",
    model.get_best_iteration()
)


# --------------------------------------------------
# 8. Validation predictions
# --------------------------------------------------

print("\nGenerating validation predictions...")

probabilities = model.predict_proba(
    X_validation
)[:, 1]

# Initial threshold. We will optimize it separately
# using validation data if justified.
THRESHOLD = 0.50

predictions = (
    probabilities >= THRESHOLD
).astype(int)


# --------------------------------------------------
# 9. Majority baseline
# --------------------------------------------------

majority_class = int(
    pd.Series(y_train).mode().iloc[0]
)

baseline_predictions = np.full(
    len(y_validation),
    majority_class,
    dtype=int
)


# --------------------------------------------------
# 10. Evaluate performance
# --------------------------------------------------

model_accuracy = accuracy_score(
    y_validation,
    predictions
)

baseline_accuracy = accuracy_score(
    y_validation,
    baseline_predictions
)

model_macro_f1 = f1_score(
    y_validation,
    predictions,
    average="macro",
    zero_division=0
)

baseline_macro_f1 = f1_score(
    y_validation,
    baseline_predictions,
    average="macro",
    zero_division=0
)

model_balanced_accuracy = balanced_accuracy_score(
    y_validation,
    predictions
)

baseline_balanced_accuracy = balanced_accuracy_score(
    y_validation,
    baseline_predictions
)


# --------------------------------------------------
# 11. Print results
# --------------------------------------------------

print("\n" + "=" * 65)
print("STAGE 1 VALIDATION RESULTS")
print("=" * 65)

print("Threshold:", THRESHOLD)

print("Model accuracy:", round(model_accuracy, 4))
print("Baseline accuracy:", round(baseline_accuracy, 4))

print("Model macro-F1:", round(model_macro_f1, 4))
print("Baseline macro-F1:", round(baseline_macro_f1, 4))

print(
    "Model balanced accuracy:",
    round(model_balanced_accuracy, 4)
)

print(
    "Baseline balanced accuracy:",
    round(baseline_balanced_accuracy, 4)
)


# --------------------------------------------------
# 12. Classification report
# --------------------------------------------------

print("\nClassification report:")

print(
    classification_report(
        y_validation,
        predictions,
        labels=[0, 1],
        target_names=[
            "Sideways",
            "Significant Movement"
        ],
        zero_division=0
    )
)


# --------------------------------------------------
# 13. Confusion matrix
# --------------------------------------------------

matrix = confusion_matrix(
    y_validation,
    predictions,
    labels=[0, 1]
)

print("\nConfusion matrix:")
print(matrix)

print("\nRows = Actual")
print("Columns = Predicted")
print("Order: Sideways, Significant Movement")


# --------------------------------------------------
# 14. Save candidate model
# --------------------------------------------------

model_package = {
    "model": model,
    "features": FEATURES,
    "classes": [0, 1],
    "class_mapping": {
        "Sideways": 0,
        "Significant Movement": 1
    },
    "horizon": 5,
    "selected_model": "CatBoost_Stage1_Movement",
    "threshold": THRESHOLD,
    "target_type": "significant_movement_vs_sideways",
    "neutral_threshold_multiplier": 0.5
}

model_path = (
    MODEL_DIR
    / "stage1_movement_5d_catboost.joblib"
)

dump(
    model_package,
    model_path
)


# --------------------------------------------------
# 15. Save validation report
# --------------------------------------------------

results = {
    "model": "CatBoost_Stage1_Movement",
    "threshold": THRESHOLD,
    "validation_observations": len(y_validation),
    "accuracy": float(model_accuracy),
    "baseline_accuracy": float(baseline_accuracy),
    "macro_f1": float(model_macro_f1),
    "baseline_macro_f1": float(baseline_macro_f1),
    "balanced_accuracy": float(model_balanced_accuracy),
    "baseline_balanced_accuracy": float(
        baseline_balanced_accuracy
    ),
    "confusion_matrix": matrix.tolist(),
    "best_iteration": int(model.get_best_iteration())
}

report_path = (
    REPORT_DIR
    / "stage1_movement_5d_validation.json"
)

import json

with open(report_path, "w") as file:
    json.dump(
        results,
        file,
        indent=4
    )


# --------------------------------------------------
# 16. Completion
# --------------------------------------------------

print("\n" + "=" * 65)
print("STAGE 1 TRAINING COMPLETED")
print("=" * 65)

print("Saved model:", model_path)
print("Saved report:", report_path)

print("\nExisting production models were not modified.")
print("Test dataset was not used for training or validation.")
