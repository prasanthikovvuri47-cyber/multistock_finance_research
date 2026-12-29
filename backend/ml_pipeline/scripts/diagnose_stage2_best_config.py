import os
import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(
    BASE_DIR, "ml_pipeline/data/processed/binary_direction_experiment"
)

MODEL_DIR = os.path.join(
    BASE_DIR, "ml_pipeline/models/binary_direction_candidates"
)

ORIGINAL_MODEL_PATH = os.path.join(
    MODEL_DIR, "binary_5d_CatBoost_regime_candidate.joblib"
)

OUTPUT_DIR = os.path.join(
    MODEL_DIR, "hyperparameter_experiments"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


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
        df["Historical_Volatility"] * df["NIFTY_Return_5D"]
    )

    df["ABS_NIFTY_TREND"] = abs(df["NIFTY_Return_5D"])

    df["VOLATILITY_TREND_STRENGTH"] = (
        df["Historical_Volatility"]
        * df["ABS_NIFTY_TREND"]
    )

    return df


def convert_labels(series):
    mapping = {
        "Downward": 0,
        "Upward": 1,
        0: 0,
        1: 1,
    }
    return series.map(mapping).astype(int)


def evaluate(name, y_true, predictions, probabilities):
    print(f"\n{'=' * 60}")
    print(name)
    print("=" * 60)

    print("Accuracy:", round(accuracy_score(y_true, predictions), 4))
    print(
        "Balanced Accuracy:",
        round(balanced_accuracy_score(y_true, predictions), 4),
    )
    print(
        "Macro F1:",
        round(f1_score(y_true, predictions, average="macro"), 4),
    )
    print("ROC AUC:", round(roc_auc_score(y_true, probabilities), 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, predictions))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            predictions,
            target_names=["Downward", "Upward"],
            zero_division=0,
        )
    )

    print("Prediction distribution:")
    print(pd.Series(predictions).value_counts().sort_index())


def main():
    print("Loading datasets...")

    train_path = os.path.join(DATA_DIR, "train_5d.csv")
    val_path = os.path.join(DATA_DIR, "validation_5d.csv")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    original_package = joblib.load(ORIGINAL_MODEL_PATH)

    features = original_package["features"]

    low_cutoff = original_package.get(
        "low_volatility_cutoff", 0.21259098440780533
    )
    high_cutoff = original_package.get(
        "high_volatility_cutoff", 0.3000850758107401
    )

    train_df = add_regime_features(
        train_df, low_cutoff, high_cutoff
    )
    val_df = add_regime_features(
        val_df, low_cutoff, high_cutoff
    )

    X_train = train_df[features].fillna(0)
    X_val = val_df[features].fillna(0)

    y_train = convert_labels(train_df["Target"])
    y_val = convert_labels(val_df["Target"])

    print("Training observations:", len(X_train))
    print("Validation observations:", len(X_val))
    print("Training distribution:")
    print(y_train.value_counts().sort_index())
    print("Validation distribution:")
    print(y_val.value_counts().sort_index())

    # Training-majority baseline
    majority_class = int(y_train.mode()[0])
    baseline_predictions = np.full(
        len(y_val), majority_class
    )

    baseline_probabilities = np.full(
        len(y_val),
        float(majority_class)
    )

    evaluate(
        "TRAINING-MAJORITY BASELINE",
        y_val,
        baseline_predictions,
        baseline_probabilities,
    )

    # Original candidate
    original_model = original_package["model"]

    original_predictions = original_model.predict(X_val)
    original_predictions = np.asarray(
        original_predictions
    ).reshape(-1).astype(int)

    original_probabilities = original_model.predict_proba(
        X_val
    )[:, 1]

    evaluate(
        "ORIGINAL REGIME-AWARE CATBOOST",
        y_val,
        original_predictions,
        original_probabilities,
    )

    # Best hyperparameter configuration from tuning
    print("\nTraining best hyperparameter configuration...")

    model = CatBoostClassifier(
        iterations=1200,
        depth=4,
        learning_rate=0.05,
        l2_leaf_reg=5,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=42,
        verbose=100,
        early_stopping_rounds=100,
        allow_writing_files=False,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        use_best_model=True,
    )

    predictions = model.predict(X_val)
    predictions = np.asarray(predictions).reshape(-1).astype(int)

    probabilities = model.predict_proba(X_val)[:, 1]

    evaluate(
        "BEST CATBOOST CONFIGURATION",
        y_val,
        predictions,
        probabilities,
    )

    print("\nBest iteration:", model.get_best_iteration())
    print(
        "Probability range:",
        round(float(probabilities.min()), 4),
        "to",
        round(float(probabilities.max()), 4),
    )
    print(
        "Mean upward probability:",
        round(float(probabilities.mean()), 4),
    )

    candidate_package = {
        "model": model,
        "features": features,
        "classes": ["Downward", "Upward"],
        "class_mapping": {
            "Downward": 0,
            "Upward": 1,
        },
        "horizon": 5,
        "selected_model": "CatBoost",
        "target_type": "volatility_adjusted_binary_direction",
        "neutral_threshold_multiplier": 0.5,
        "threshold": 0.5,
        "low_volatility_cutoff": low_cutoff,
        "high_volatility_cutoff": high_cutoff,
        "hyperparameters": {
            "depth": 4,
            "learning_rate": 0.05,
            "l2_leaf_reg": 5,
            "iterations": 1200,
        },
    }

    output_path = os.path.join(
        OUTPUT_DIR,
        "stage2_catboost_depth4_lr005_l2_5.joblib",
    )

    joblib.dump(candidate_package, output_path)

    print("\nCandidate saved successfully:")
    print(output_path)
    print("\nValidation diagnostics completed.")
    print("The test dataset was not used.")


if __name__ == "__main__":
    main()