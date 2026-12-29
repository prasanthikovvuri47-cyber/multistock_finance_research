
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

# ============================================================
# CONFIGURATION
# ============================================================

BASE = Path(__file__).resolve().parents[1]

DATA_DIR = (
    BASE / "data" / "processed" /
    "market_relative_experiment"
)

MODEL_DIR = BASE / "models" / "market_relative_candidates"
REPORT_DIR = BASE / "data" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [5, 10, 20]

TARGET = "Target"

# These nine columns are the additional experimental features.
MARKET_FEATURES = [
    "BANKNIFTY_Return_20D",
    "NIFTY_RS_5D",
    "NIFTY_RS_20D",
    "BANKNIFTY_RS_5D",
    "BANKNIFTY_RS_20D",
    "NIFTY_TREND",
    "BANKNIFTY_TREND",
    "HIGH_VOLATILITY",
    "LOW_VOLATILITY",
]

# Identifiers, labels, future information and raw price columns
# must never be used as model inputs.
EXCLUDED_COLUMNS = {
    "Date",
    "Symbol",
    "Target",
    "Future_Return",
    "Future_Close",
    "Horizon",
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
}

RANDOM_STATE = 42


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def get_models():

    models = {
        "RandomForest": RandomForestClassifier(
            n_estimators=400,
            max_depth=12,
            min_samples_split=20,
            min_samples_leaf=10,
            max_features="sqrt",
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    }

    # Add XGBoost when installed.
    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    except ImportError:
        print("XGBoost is not installed. Skipping.")

    # Add LightGBM when installed.
    try:
        from lightgbm import LGBMClassifier

        models["LightGBM"] = LGBMClassifier(
            n_estimators=400,
            max_depth=-1,
            num_leaves=31,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1,
        )

    except ImportError:
        print("LightGBM is not installed. Skipping.")

    # Add CatBoost when installed.
    try:
        from catboost import CatBoostClassifier

        models["CatBoost"] = CatBoostClassifier(
            iterations=400,
            depth=6,
            learning_rate=0.03,
            loss_function="MultiClass",
            auto_class_weights="Balanced",
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )

    except ImportError:
        print("CatBoost is not installed. Skipping.")

    return models


# ============================================================
# FEATURE SELECTION
# ============================================================

def get_feature_columns(df, experiment):

    excluded = set(EXCLUDED_COLUMNS)

    if experiment == "volatility_only":
        excluded.update(MARKET_FEATURES)

    features = [
        column
        for column in df.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(df[column])
    ]

    if not features:
        raise ValueError("No numeric feature columns found.")

    return features


# ============================================================
# METRICS
# ============================================================

def evaluate_model(model, X, y):

    predictions = model.predict(X)

    return {
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, predictions)
        ),
        "macro_f1": float(
            f1_score(
                y,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "predictions": predictions,
    }


# ============================================================
# TRAIN ONE EXPERIMENT
# ============================================================

def train_experiment(
    horizon,
    experiment,
    train_df,
    validation_df,
    test_df,
):

    print("\n" + "-" * 65)
    print(f"HORIZON: {horizon} DAYS")
    print(f"EXPERIMENT: {experiment}")
    print("-" * 65)

    feature_columns = get_feature_columns(
        train_df,
        experiment,
    )

    print("Number of features:", len(feature_columns))
    print("Training rows:", len(train_df))
    print("Validation rows:", len(validation_df))
    print("Test rows:", len(test_df))

    # Confirm that feature columns are consistent.
    for name, frame in [
        ("validation", validation_df),
        ("test", test_df),
    ]:
        missing = set(feature_columns) - set(frame.columns)

        if missing:
            raise ValueError(
                f"Missing features in {name}: {missing}"
            )

    X_train = train_df[feature_columns].astype(float)
    X_validation = validation_df[feature_columns].astype(float)
    X_test = test_df[feature_columns].astype(float)

    y_train = train_df[TARGET]
    y_validation = validation_df[TARGET]
    y_test = test_df[TARGET]

    # Consistent class labels across model implementations.
    classes = sorted(y_train.unique().tolist())

    if len(classes) < 2:
        raise ValueError("Training data has fewer than two classes.")

    class_to_number = {
        label: index
        for index, label in enumerate(classes)
    }

    y_train_encoded = y_train.map(class_to_number)
    y_validation_encoded = y_validation.map(class_to_number)
    y_test_encoded = y_test.map(class_to_number)

    if (
        y_validation_encoded.isna().any()
        or y_test_encoded.isna().any()
    ):
        raise ValueError(
            "Validation or test contains a class not present in training."
        )

    y_train_encoded = y_train_encoded.astype(int)
    y_validation_encoded = y_validation_encoded.astype(int)
    y_test_encoded = y_test_encoded.astype(int)

    models = get_models()

    results = []
    fitted_models = {}

    # --------------------------------------------------------
    # TRAIN AND SELECT USING VALIDATION MACRO-F1
    # --------------------------------------------------------

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        if model_name == "XGBoost":
            sample_weights = compute_sample_weight(
                class_weight="balanced",
                y=y_train_encoded,
            )

            model.fit(
                X_train,
                y_train_encoded,
                sample_weight=sample_weights,
                eval_set=[
                    (X_validation, y_validation_encoded)
                ],
                verbose=False,
            )

        elif model_name == "CatBoost":
            model.fit(
                X_train,
                y_train_encoded,
                eval_set=(
                    X_validation,
                    y_validation_encoded,
                ),
                early_stopping_rounds=50,
                verbose=False,
            )

        else:
            model.fit(
                X_train,
                y_train_encoded,
            )

        validation_metrics = evaluate_model(
            model,
            X_validation,
            y_validation_encoded,
        )

        results.append({
            "model": model_name,
            "validation_accuracy":
                validation_metrics["accuracy"],
            "validation_balanced_accuracy":
                validation_metrics["balanced_accuracy"],
            "validation_macro_f1":
                validation_metrics["macro_f1"],
            "validation_weighted_f1":
                validation_metrics["weighted_f1"],
        })

        fitted_models[model_name] = model

        print(
            f"Validation Accuracy: "
            f"{validation_metrics['accuracy']:.4f}"
        )

        print(
            f"Validation Balanced Accuracy: "
            f"{validation_metrics['balanced_accuracy']:.4f}"
        )

        print(
            f"Validation Macro-F1: "
            f"{validation_metrics['macro_f1']:.4f}"
        )

    # Select using validation macro-F1 only.
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "validation_macro_f1",
        ascending=False,
    )

    best_name = results_df.iloc[0]["model"]
    best_model = fitted_models[best_name]

    print("\nSelected model:", best_name)

    # --------------------------------------------------------
    # TEST ONLY AFTER MODEL SELECTION
    # --------------------------------------------------------

    test_metrics = evaluate_model(
        best_model,
        X_test,
        y_test_encoded,
    )

    predictions = test_metrics.pop("predictions")

    decoded_predictions = [
        classes[int(value)]
        for value in predictions
    ]

    print("\nFINAL TEST RESULTS")
    print("Model:", best_name)

    print(
        f"Accuracy: "
        f"{test_metrics['accuracy']:.4f}"
    )

    print(
        f"Balanced Accuracy: "
        f"{test_metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"Macro-F1: "
        f"{test_metrics['macro_f1']:.4f}"
    )

    print(
        f"Weighted F1: "
        f"{test_metrics['weighted_f1']:.4f}"
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_test_encoded,
            predictions,
            labels=list(range(len(classes))),
            target_names=[str(c) for c in classes],
            zero_division=0,
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_test_encoded,
            predictions,
            labels=list(range(len(classes))),
        )
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model_path = (
        MODEL_DIR /
        f"{experiment}_{horizon}d_{best_name}.joblib"
    )

    joblib.dump(
        {
            "model": best_model,
            "features": feature_columns,
            "classes": classes,
            "experiment": experiment,
            "horizon": horizon,
            "selected_model": best_name,
        },
        model_path,
    )

    print("\nSaved model:", model_path)

    return {
        "horizon": horizon,
        "experiment": experiment,
        "selected_model": best_name,
        "number_of_features": len(feature_columns),
        "train_rows": len(train_df),
        "validation_rows": len(validation_df),
        "test_rows": len(test_df),
        "validation_results": results,
        "test_metrics": test_metrics,
        "model_path": str(model_path),
        "classes": [str(c) for c in classes],
    }


# ============================================================
# MAIN
# ============================================================

def main():

    all_results = []

    for horizon in HORIZONS:

        print("\n" + "=" * 70)
        print(f"LOADING {horizon}-DAY DATA")
        print("=" * 70)

        train_df = pd.read_csv(
            DATA_DIR / f"train_{horizon}d.csv"
        )

        validation_df = pd.read_csv(
            DATA_DIR / f"validation_{horizon}d.csv"
        )

        test_df = pd.read_csv(
            DATA_DIR / f"test_{horizon}d.csv"
        )

        # ----------------------------------------------------
        # BASIC VALIDATION
        # ----------------------------------------------------

        for name, df in [
            ("train", train_df),
            ("validation", validation_df),
            ("test", test_df),
        ]:

            if TARGET not in df.columns:
                raise ValueError(
                    f"Target column missing from {name}"
                )

            if df.isna().any().any():
                raise ValueError(
                    f"Missing values found in {name}"
                )

        # ----------------------------------------------------
        # TRAIN BOTH EXPERIMENTS ON IDENTICAL ROWS
        # ----------------------------------------------------

        for experiment in [
            "volatility_only",
            "market_relative",
        ]:

            result = train_experiment(
                horizon,
                experiment,
                train_df,
                validation_df,
                test_df,
            )

            all_results.append(result)

    # ========================================================
    # SAVE FINAL REPORT
    # ========================================================

    report_path = (
        REPORT_DIR /
        "market_relative_model_comparison.json"
    )

    with open(report_path, "w") as file:
        json.dump(
            all_results,
            file,
            indent=4,
        )

    # ========================================================
    # PRINT COMPARISON
    # ========================================================

    print("\n" + "=" * 75)
    print("FINAL MODEL COMPARISON")
    print("=" * 75)

    comparison = []

    for result in all_results:

        metrics = result["test_metrics"]

        comparison.append({
            "Horizon": result["horizon"],
            "Experiment": result["experiment"],
            "Model": result["selected_model"],
            "Features": result["number_of_features"],
            "Test Accuracy": round(
                metrics["accuracy"], 4
            ),
            "Balanced Accuracy": round(
                metrics["balanced_accuracy"], 4
            ),
            "Macro F1": round(
                metrics["macro_f1"], 4
            ),
            "Weighted F1": round(
                metrics["weighted_f1"], 4
            ),
        })

    comparison_df = pd.DataFrame(comparison)

    print(
        comparison_df.to_string(index=False)
    )

    csv_path = (
        REPORT_DIR /
        "market_relative_model_comparison.csv"
    )

    comparison_df.to_csv(
        csv_path,
        index=False,
    )

    print("\nJSON report:", report_path)
    print("CSV report:", csv_path)
    print("Candidate models:", MODEL_DIR)


if __name__ == "__main__":
    main()
