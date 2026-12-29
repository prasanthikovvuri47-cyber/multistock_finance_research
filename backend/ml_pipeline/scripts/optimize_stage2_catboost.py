
from pathlib import Path
from itertools import product

import joblib
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
)

BASE = Path(__file__).resolve().parents[2]

DATA_DIR = BASE / "ml_pipeline/data/processed/binary_direction_experiment"
MODEL_DIR = BASE / "ml_pipeline/models/binary_direction_candidates"
REPORT_DIR = BASE / "ml_pipeline/data/reports"

ORIGINAL_PATH = MODEL_DIR / "binary_5d_CatBoost_regime_candidate.joblib"

OUTPUT_DIR = MODEL_DIR / "hyperparameter_experiments"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading original Stage 2 package...")

package = joblib.load(ORIGINAL_PATH)

original_model = package["model"]
features = package["features"]

print("Loading training and validation datasets...")

train_df = pd.read_csv(DATA_DIR / "train_5d.csv")
val_df = pd.read_csv(DATA_DIR / "validation_5d.csv")

# --------------------------------------------------
# CONSISTENT TARGET ENCODING
# --------------------------------------------------

label_mapping = {
    "Downward": 0,
    "Upward": 1,
    0: 0,
    1: 1,
}

y_train = train_df["Target"].map(label_mapping)
y_val = val_df["Target"].map(label_mapping)

if y_train.isna().any() or y_val.isna().any():
    raise ValueError("Unexpected target labels found.")

y_train = y_train.astype(int)
y_val = y_val.astype(int)

print("\nTarget distribution:")
print(y_train.value_counts().sort_index())

# --------------------------------------------------
# RECREATE REGIME FEATURES
# --------------------------------------------------

low_cutoff = train_df[
    "Historical_Volatility"
].quantile(0.33)

high_cutoff = train_df[
    "Historical_Volatility"
].quantile(0.67)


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


train_df = add_regime_features(train_df)
val_df = add_regime_features(val_df)

missing = [f for f in features if f not in train_df.columns]

if missing:
    raise ValueError(f"Missing features: {missing}")

X_train = train_df[features]
X_val = val_df[features]

# --------------------------------------------------
# ORIGINAL MODEL BASELINE
# --------------------------------------------------

print("\nEvaluating original model...")

baseline_prediction = original_model.predict(
    X_val
).reshape(-1)

baseline_prediction = pd.Series(
    baseline_prediction
).map(label_mapping).astype(int)

baseline_metrics = {
    "accuracy": accuracy_score(
        y_val, baseline_prediction
    ),
    "macro_f1": f1_score(
        y_val,
        baseline_prediction,
        average="macro",
        zero_division=0,
    ),
    "balanced_accuracy": balanced_accuracy_score(
        y_val,
        baseline_prediction,
    ),
}

print("Original model:", baseline_metrics)

# --------------------------------------------------
# HYPERPARAMETER GRID
# --------------------------------------------------

depths = [4, 5, 6, 7]
learning_rates = [0.02, 0.03, 0.05]
l2_values = [3, 5, 7]

experiments = list(
    product(depths, learning_rates, l2_values)
)

print("\nTotal experiments:", len(experiments))

results = []

# --------------------------------------------------
# TRAIN EXPERIMENTS
# --------------------------------------------------

for index, (depth, lr, l2) in enumerate(
    experiments, start=1
):

    print(
        f"\nExperiment {index}/{len(experiments)}: "
        f"depth={depth}, lr={lr}, l2={l2}"
    )

    model = CatBoostClassifier(
        iterations=1200,
        depth=depth,
        learning_rate=lr,
        l2_leaf_reg=l2,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=100,
        verbose=False,
    )

    predictions = model.predict(X_val).reshape(-1)
    predictions = predictions.astype(int)

    accuracy = accuracy_score(y_val, predictions)

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0,
    )

    balanced_acc = balanced_accuracy_score(
        y_val,
        predictions,
    )

    best_iteration = model.get_best_iteration()

    print(
        f"Accuracy={accuracy:.4f}, "
        f"Macro-F1={macro_f1:.4f}, "
        f"Balanced={balanced_acc:.4f}, "
        f"Best iteration={best_iteration}"
    )

    results.append({
        "experiment": f"depth{depth}_lr{lr}_l2{l2}",
        "depth": depth,
        "learning_rate": lr,
        "l2_leaf_reg": l2,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "best_iteration": best_iteration,
    })

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

results_df = pd.DataFrame(results).sort_values(
    ["macro_f1", "balanced_accuracy"],
    ascending=False,
)

print("\n" + "=" * 70)
print("CATBOOST HYPERPARAMETER RESULTS")
print("=" * 70)

print(results_df.head(15).to_string(index=False))

print("\nOriginal model metrics:")
print(baseline_metrics)

# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

results_path = (
    REPORT_DIR / "stage2_catboost_hyperparameter_results.csv"
)

results_df.to_csv(
    results_path,
    index=False,
)

print("\nResults saved:", results_path)
print("Original model was not modified.")
print("Test data was not used.")
