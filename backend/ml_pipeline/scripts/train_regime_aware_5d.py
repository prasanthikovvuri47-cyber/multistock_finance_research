
import numpy as np
import pandas as pd

from pathlib import Path
from joblib import load, dump
from catboost import CatBoostClassifier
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

OUTPUT_DIR = (
    BASE_DIR
    / "ml_pipeline"
    / "models"
    / "binary_direction_candidates"
)

REPORT_DIR = (
    BASE_DIR
    / "ml_pipeline"
    / "data"
    / "reports"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_MAPPING = {
    "Downward": 0,
    "Upward": 1
}


# --------------------------------------------------
# 2. Load datasets and original model package
# --------------------------------------------------

print("Loading training data...")
train_df = pd.read_csv(DATA_DIR / "train_5d.csv")

print("Loading validation data...")
validation_df = pd.read_csv(DATA_DIR / "validation_5d.csv")

print("Loading test data for feature consistency checks...")
test_df = pd.read_csv(DATA_DIR / "test_5d.csv")

print("Loading original CatBoost package...")
original_package = load(MODEL_PATH)

original_model = original_package["model"]
original_features = list(original_package["features"])

print("Original features:", len(original_features))


# --------------------------------------------------
# 3. Validate required columns
# --------------------------------------------------

required = [
    "Target",
    "Historical_Volatility",
    "NIFTY_Return_20D"
]

for name, df in [
    ("Training", train_df),
    ("Validation", validation_df),
    ("Test", test_df)
]:
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"{name} data missing columns: {missing}"
        )

missing_features = [
    col for col in original_features
    if col not in train_df.columns
    or col not in validation_df.columns
    or col not in test_df.columns
]

if missing_features:
    raise ValueError(
        f"Original model features missing: {missing_features}"
    )


# --------------------------------------------------
# 4. Calculate regime cutoffs from training data only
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
# 5. Add regime-aware features
# --------------------------------------------------

def add_regime_features(df):

    df = df.copy()

    volatility = df["Historical_Volatility"].astype(float)

    nifty_return = df["NIFTY_Return_20D"].astype(float)

    # Volatility regime indicators
    df["REGIME_LOW_VOL"] = (
        volatility <= low_cutoff
    ).astype(int)

    df["REGIME_HIGH_VOL"] = (
        volatility >= high_cutoff
    ).astype(int)

    # Market direction indicators
    df["REGIME_POSITIVE_NIFTY"] = (
        nifty_return > 0
    ).astype(int)

    df["REGIME_NEGATIVE_NIFTY"] = (
        nifty_return < 0
    ).astype(int)

    # Interaction features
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


train_df = add_regime_features(train_df)
validation_df = add_regime_features(validation_df)
test_df = add_regime_features(test_df)

new_features = [
    "REGIME_LOW_VOL",
    "REGIME_HIGH_VOL",
    "REGIME_POSITIVE_NIFTY",
    "REGIME_NEGATIVE_NIFTY",
    "VOL_NIFTY_INTERACTION",
    "ABS_NIFTY_TREND",
    "VOLATILITY_TREND_STRENGTH"
]

features = original_features + new_features

print("\nTotal regime-aware features:", len(features))


# --------------------------------------------------
# 6. Prepare training and validation data
# --------------------------------------------------

X_train = train_df[features].apply(
    pd.to_numeric,
    errors="coerce"
)

X_validation = validation_df[features].apply(
    pd.to_numeric,
    errors="coerce"
)

if X_train.isna().any().any():
    raise ValueError("Missing values in training features.")

if X_validation.isna().any().any():
    raise ValueError("Missing values in validation features.")

y_train = (
    train_df["Target"]
    .map(CLASS_MAPPING)
)

y_validation = (
    validation_df["Target"]
    .map(CLASS_MAPPING)
)

if y_train.isna().any() or y_validation.isna().any():
    raise ValueError("Unknown target values found.")

y_train = y_train.to_numpy(dtype=int)
y_validation = y_validation.to_numpy(dtype=int)


# --------------------------------------------------
# 7. Train regime-aware CatBoost
# --------------------------------------------------

print("\nTraining regime-aware CatBoost model...")

params = original_model.get_params()

# Keep the original model's main hyperparameters.
params["verbose"] = False
params["allow_writing_files"] = False
params["random_seed"] = 42

regime_model = CatBoostClassifier(**params)

regime_model.fit(
    X_train,
    y_train
)

print("Training completed.")


# --------------------------------------------------
# 8. Generate validation predictions
# --------------------------------------------------

validation_predictions = np.asarray(
    regime_model.predict(X_validation)
).reshape(-1).astype(int)


# --------------------------------------------------
# 9. Generate baseline predictions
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
# 10. Evaluate both models on validation data
# --------------------------------------------------

original_validation_X = validation_df[
    original_features
].apply(pd.to_numeric, errors="coerce")

if original_validation_X.isna().any().any():
    raise ValueError("Missing original validation features.")

original_predictions = np.asarray(
    original_model.predict(original_validation_X)
).reshape(-1).astype(int)

results = []

for name, predictions in [
    ("Original CatBoost", original_predictions),
    ("Regime-aware CatBoost", validation_predictions),
    ("Training-majority baseline", baseline_predictions)
]:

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

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro_F1": macro_f1
    })

results_df = pd.DataFrame(results)

print("\n" + "=" * 65)
print("VALIDATION COMPARISON")
print("=" * 65)

print(
    results_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Macro_F1": "{:.4f}".format
        }
    )
)


# --------------------------------------------------
# 11. Save validation results
# --------------------------------------------------

report_path = (
    REPORT_DIR
    / "binary_5d_regime_aware_validation.csv"
)

results_df.to_csv(
    report_path,
    index=False
)


# --------------------------------------------------
# 12. Save candidate separately
# --------------------------------------------------

candidate_package = {
    "model": regime_model,
    "features": features,
    "classes": original_package["classes"],
    "class_mapping": original_package["class_mapping"],
    "horizon": 5,
    "selected_model": "CatBoost_Regime_Aware",
    "target_type": original_package["target_type"],
    "neutral_threshold_multiplier": (
        original_package["neutral_threshold_multiplier"]
    ),
    "experiment": "regime_aware_5d"
}

candidate_path = (
    OUTPUT_DIR
    / "binary_5d_CatBoost_regime_candidate.joblib"
)

dump(candidate_package, candidate_path)

print("\n" + "=" * 65)
print("EXPERIMENT COMPLETED")
print("=" * 65)

print("Validation report:", report_path)
print("Candidate model:", candidate_path)

print(
    "\nOriginal CatBoost and production models were not modified."
)
print("Test data was not used for model fitting or selection.")
