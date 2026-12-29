
from pathlib import Path

import joblib
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
)

BASE = Path(__file__).resolve().parents[2]

DATA_DIR = BASE / "ml_pipeline/data/processed/binary_direction_experiment"
MODEL_DIR = BASE / "ml_pipeline/models/binary_direction_candidates"
REPORT_DIR = BASE / "ml_pipeline/data/reports"

ORIGINAL_MODEL_PATH = (
    MODEL_DIR / "binary_5d_CatBoost_regime_candidate.joblib"
)

OUTPUT_DIR = MODEL_DIR / "feature_selection_experiments"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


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


# --------------------------------------------------
# LOAD ORIGINAL PACKAGE
# --------------------------------------------------

print("Loading original Stage 2 candidate...")

package = joblib.load(ORIGINAL_MODEL_PATH)

original_model = package["model"]
all_features = package["features"]

print("Original model:", package.get("selected_model"))
print("Expected features:", len(all_features))

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("\nLoading binary datasets...")

train_df = pd.read_csv(DATA_DIR / "train_5d.csv")
validation_df = pd.read_csv(DATA_DIR / "validation_5d.csv")

# --------------------------------------------------
# RECREATE TRAINING REGIME CUTOFFS
# --------------------------------------------------

# These must be calculated from the original Stage 2
# binary training data, exactly as in its training script.

low_cutoff = train_df[
    "Historical_Volatility"
].quantile(0.33)

high_cutoff = train_df[
    "Historical_Volatility"
].quantile(0.67)

print("\nRegime cutoffs:")
print("Low:", low_cutoff)
print("High:", high_cutoff)

train_df = add_regime_features(
    train_df,
    low_cutoff,
    high_cutoff,
)

validation_df = add_regime_features(
    validation_df,
    low_cutoff,
    high_cutoff,
)

# --------------------------------------------------
# CHECK FEATURES
# --------------------------------------------------

missing_train = [
    f for f in all_features if f not in train_df.columns
]

missing_val = [
    f for f in all_features if f not in validation_df.columns
]

if missing_train or missing_val:
    raise ValueError(
        f"Missing training features: {missing_train}\n"
        f"Missing validation features: {missing_val}"
    )

y_train = train_df["Target"]
y_val = validation_df["Target"]

# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

importance = original_model.get_feature_importance()

importance_df = pd.DataFrame({
    "Feature": all_features,
    "Importance": importance,
}).sort_values(
    "Importance",
    ascending=False,
).reset_index(drop=True)

feature_sets = {
    "all_35": all_features,
    "top_20": importance_df.head(20)["Feature"].tolist(),
    "top_15": importance_df.head(15)["Feature"].tolist(),
    "top_10": importance_df.head(10)["Feature"].tolist(),
}

# --------------------------------------------------
# TRAIN EXPERIMENTAL MODELS
# --------------------------------------------------

results = []
candidate_packages = {}

params = original_model.get_params()

for experiment_name, selected_features in feature_sets.items():

    print("\n" + "=" * 65)
    print("EXPERIMENT:", experiment_name)
    print("Feature count:", len(selected_features))
    print("=" * 65)

    model = CatBoostClassifier(**params)

    model.fit(
        train_df[selected_features],
        y_train,
        eval_set=(
            validation_df[selected_features],
            y_val,
        ),
        early_stopping_rounds=100,
        verbose=False,
    )

    predictions = model.predict(
        validation_df[selected_features]
    ).reshape(-1)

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

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")
    print(f"Balanced accuracy: {balanced_acc:.4f}")
    print("Best iteration:", model.get_best_iteration())

    print(
        classification_report(
            y_val,
            predictions,
            zero_division=0,
        )
    )

    results.append({
        "experiment": experiment_name,
        "feature_count": len(selected_features),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "best_iteration": model.get_best_iteration(),
    })

    candidate_packages[experiment_name] = {
        "model": model,
        "features": selected_features,
        "classes": package.get("classes"),
        "class_mapping": package.get("class_mapping"),
        "horizon": package.get("horizon", "5d"),
        "selected_model": f"CatBoost_{experiment_name}",
        "target_type": package.get("target_type"),
        "neutral_threshold_multiplier": package.get(
            "neutral_threshold_multiplier"
        ),
        "low_volatility_cutoff": float(low_cutoff),
        "high_volatility_cutoff": float(high_cutoff),
    }

# --------------------------------------------------
# RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results).sort_values(
    "macro_f1",
    ascending=False,
)

print("\n" + "=" * 65)
print("FEATURE SELECTION COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

# --------------------------------------------------
# SAVE CANDIDATES
# --------------------------------------------------

for name, candidate in candidate_packages.items():

    path = OUTPUT_DIR / f"stage2_{name}.joblib"

    joblib.dump(candidate, path)

    print("Saved:", path)

results_path = (
    REPORT_DIR / "stage2_feature_selection_comparison.csv"
)

results_df.to_csv(results_path, index=False)

print("\nReport saved:", results_path)
print("Original Stage 2 model was not modified.")
print("Test dataset was not used.")
