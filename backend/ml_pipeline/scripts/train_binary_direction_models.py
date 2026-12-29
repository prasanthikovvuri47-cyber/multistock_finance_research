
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
    f1_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]

DATA_DIR = (
    BASE / "data" / "processed" /
    "binary_direction_experiment"
)

MODEL_DIR = (
    BASE / "models" /
    "binary_direction_candidates"
)

REPORT_DIR = BASE / "data" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [5, 10, 20]

RANDOM_STATE = 42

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

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

    except ImportError:
        print("XGBoost not installed.")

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
        print("LightGBM not installed.")

    try:
        from catboost import CatBoostClassifier

        models["CatBoost"] = CatBoostClassifier(
            iterations=400,
            depth=6,
            learning_rate=0.03,
            loss_function="Logloss",
            auto_class_weights="Balanced",
            random_seed=RANDOM_STATE,
            verbose=False,
            allow_writing_files=False,
            thread_count=-1,
        )

    except ImportError:
        print("CatBoost not installed.")

    return models


# ============================================================
# METRICS
# ============================================================

def evaluate(model, X, y):

    prediction = model.predict(X)

    return {
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(
            y,
            prediction,
        ),
        "macro_f1": f1_score(
            y,
            prediction,
            average="macro",
            zero_division=0,
        ),
        "weighted_f1": f1_score(
            y,
            prediction,
            average="weighted",
            zero_division=0,
        ),
        "predictions": prediction,
    }


# ============================================================
# MAIN TRAINING
# ============================================================

def main():

    all_results = []

    for horizon in HORIZONS:

        print("\n" + "=" * 70)
        print(f"TRAINING BINARY {horizon}-DAY MODEL")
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
        # VALIDATION
        # ----------------------------------------------------

        for name, df in [
            ("train", train_df),
            ("validation", validation_df),
            ("test", test_df),
        ]:

            if df.isna().any().any():
                raise ValueError(
                    f"Missing values found in {name}"
                )

            if set(df["Target"].unique()) != {
                "Upward", "Downward"
            }:
                raise ValueError(
                    f"Unexpected target classes in {name}"
                )

        # ----------------------------------------------------
        # FEATURE SELECTION
        # ----------------------------------------------------

        features = [
            col
            for col in train_df.columns
            if col not in EXCLUDED_COLUMNS
            and pd.api.types.is_numeric_dtype(
                train_df[col]
            )
        ]

        if not features:
            raise ValueError("No model features found.")

        X_train = train_df[features].astype(float)
        X_validation = validation_df[features].astype(float)
        X_test = test_df[features].astype(float)

        # Downward = 0, Upward = 1
        class_mapping = {
            "Downward": 0,
            "Upward": 1,
        }

        y_train = (
            train_df["Target"]
            .map(class_mapping)
            .astype(int)
        )

        y_validation = (
            validation_df["Target"]
            .map(class_mapping)
            .astype(int)
        )

        y_test = (
            test_df["Target"]
            .map(class_mapping)
            .astype(int)
        )

        print("Features:", len(features))
        print("Train:", len(X_train))
        print("Validation:", len(X_validation))
        print("Test:", len(X_test))

        # ----------------------------------------------------
        # TRAIN MODELS
        # ----------------------------------------------------

        models = get_models()

        validation_results = []
        fitted_models = {}

        for model_name, model in models.items():

            print(f"\nTraining {model_name}...")

            model.fit(
                X_train,
                y_train,
            )

            result = evaluate(
                model,
                X_validation,
                y_validation,
            )

            print(
                "Validation accuracy:",
                round(result["accuracy"], 4),
            )

            print(
                "Validation balanced accuracy:",
                round(result["balanced_accuracy"], 4),
            )

            print(
                "Validation macro-F1:",
                round(result["macro_f1"], 4),
            )

            validation_results.append({
                "model": model_name,
                "accuracy": result["accuracy"],
                "balanced_accuracy":
                    result["balanced_accuracy"],
                "macro_f1": result["macro_f1"],
                "weighted_f1": result["weighted_f1"],
            })

            fitted_models[model_name] = model

        # ----------------------------------------------------
        # SELECT MODEL USING VALIDATION MACRO-F1
        # ----------------------------------------------------

        validation_df_results = pd.DataFrame(
            validation_results
        ).sort_values(
            "macro_f1",
            ascending=False,
        )

        best_name = validation_df_results.iloc[0]["model"]

        best_model = fitted_models[best_name]

        print("\nSelected model:", best_name)

        # ----------------------------------------------------
        # FINAL TEST EVALUATION
        # ----------------------------------------------------

        test_result = evaluate(
            best_model,
            X_test,
            y_test,
        )

        predictions = test_result.pop("predictions")

        print("\nFINAL TEST RESULTS")

        for metric, value in test_result.items():
            print(f"{metric}: {value:.4f}")

        print("\nClassification report:")

        print(
            classification_report(
                y_test,
                predictions,
                labels=[0, 1],
                target_names=["Downward", "Upward"],
                zero_division=0,
            )
        )

        print("\nConfusion matrix:")

        print(
            confusion_matrix(
                y_test,
                predictions,
                labels=[0, 1],
            )
        )

        # ----------------------------------------------------
        # BASELINE
        # ----------------------------------------------------

        majority_class = int(
            y_train.value_counts().idxmax()
        )

        baseline_predictions = np.repeat(
            majority_class,
            len(y_test),
        )

        baseline_accuracy = accuracy_score(
            y_test,
            baseline_predictions,
        )

        baseline_macro_f1 = f1_score(
            y_test,
            baseline_predictions,
            average="macro",
            zero_division=0,
        )

        print("\nTraining-majority baseline:")

        print(
            "Test accuracy:",
            round(baseline_accuracy, 4),
        )

        print(
            "Test macro-F1:",
            round(baseline_macro_f1, 4),
        )

        # ----------------------------------------------------
        # SAVE MODEL
        # ----------------------------------------------------

        model_path = (
            MODEL_DIR /
            f"binary_{horizon}d_{best_name}.joblib"
        )

        joblib.dump(
            {
                "model": best_model,
                "features": features,
                "classes": ["Downward", "Upward"],
                "class_mapping": class_mapping,
                "horizon": horizon,
                "selected_model": best_name,
                "target_type": "binary_direction",
                "neutral_threshold_multiplier": 0.5,
            },
            model_path,
        )

        print("\nSaved model:", model_path)

        all_results.append({
            "horizon": horizon,
            "selected_model": best_name,
            "features": len(features),
            "train_rows": len(train_df),
            "validation_rows": len(validation_df),
            "test_rows": len(test_df),
            "validation_results": validation_results,
            "test_metrics": test_result,
            "baseline_accuracy": baseline_accuracy,
            "baseline_macro_f1": baseline_macro_f1,
            "model_path": str(model_path),
        })

    # --------------------------------------------------------
    # SAVE REPORT
    # --------------------------------------------------------

    report_path = (
        REPORT_DIR /
        "binary_direction_model_results.json"
    )

    with open(report_path, "w") as file:
        json.dump(
            all_results,
            file,
            indent=4,
        )

    print("\n" + "=" * 70)
    print("BINARY DIRECTION TRAINING COMPLETED")
    print("=" * 70)

    for result in all_results:

        print(
            f"{result['horizon']}D | "
            f"{result['selected_model']} | "
            f"Accuracy: "
            f"{result['test_metrics']['accuracy']:.4f} | "
            f"Macro-F1: "
            f"{result['test_metrics']['macro_f1']:.4f} | "
            f"Baseline: "
            f"{result['baseline_accuracy']:.4f}"
        )

    print("\nReport:", report_path)


if __name__ == "__main__":
    main()
