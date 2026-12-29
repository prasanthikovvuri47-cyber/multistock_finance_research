
import json
import time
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
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "data" / "processed" / "splits"
MODEL_DIR = BASE_DIR / "models" / "candidates"
REPORT_DIR = BASE_DIR / "data" / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [5, 10, 20]

RANDOM_STATE = 42

TARGET_COLUMN = "Target"

EXCLUDED_COLUMNS = {
    "Date",
    "Symbol",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "Future_Return",
    "Target",
    "Horizon",
}


def load_dataset(split, horizon):
    path = DATA_DIR / f"{split}_{horizon}d.csv"

    if not path.exists():
        raise FileNotFoundError(path)

    return pd.read_csv(path, parse_dates=["Date"])


def prepare_features(train, validation, test):

    feature_columns = [
        column
        for column in train.columns
        if column not in EXCLUDED_COLUMNS
    ]

    if not feature_columns:
        raise ValueError("No feature columns found.")

    for name, df in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        missing = set(feature_columns) - set(df.columns)

        if missing:
            raise ValueError(
                f"{name} missing features: {missing}"
            )

    X_train = train[feature_columns].astype(np.float32)
    X_validation = validation[feature_columns].astype(np.float32)
    X_test = test[feature_columns].astype(np.float32)

    for name, X in [
        ("train", X_train),
        ("validation", X_validation),
        ("test", X_test),
    ]:
        if not np.isfinite(X.to_numpy()).all():
            raise ValueError(
                f"Invalid numeric feature values in {name}."
            )

    return X_train, X_validation, X_test, feature_columns


def create_models():

    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=5,
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "XGBoost": XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
        ),

        "LightGBM": LGBMClassifier(
            n_estimators=400,
            learning_rate=0.04,
            max_depth=-1,
            num_leaves=31,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1,
        ),

        "CatBoost": CatBoostClassifier(
            iterations=400,
            depth=6,
            learning_rate=0.04,
            loss_function="MultiClass",
            random_seed=RANDOM_STATE,
            verbose=False,
            thread_count=-1,
            allow_writing_files=False,
        ),
    }


def calculate_metrics(y_true, predictions):

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1, 2],
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            predictions,
            labels=[0, 1, 2],
            target_names=["Downward", "Sideways", "Upward"],
            output_dict=True,
            zero_division=0,
        ),
    }


def train_horizon(horizon):

    print("\n" + "=" * 60)
    print(f"TRAINING {horizon}-DAY MODELS")
    print("=" * 60)

    train = load_dataset("train", horizon)
    validation = load_dataset("validation", horizon)
    test = load_dataset("test", horizon)

    X_train, X_validation, X_test, feature_columns = (
        prepare_features(train, validation, test)
    )

    # Fixed label mapping across all datasets.
    label_mapping = {
        "Downward": 0,
        "Sideways": 1,
        "Upward": 2,
    }

    for name, df in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:
        unknown = set(df[TARGET_COLUMN].unique()) - set(
            label_mapping
        )

        if unknown:
            raise ValueError(
                f"Unexpected labels in {name}: {unknown}"
            )

    y_train = train[TARGET_COLUMN].map(label_mapping).to_numpy()
    y_validation = (
        validation[TARGET_COLUMN].map(label_mapping).to_numpy()
    )
    y_test = test[TARGET_COLUMN].map(label_mapping).to_numpy()

    if len(np.unique(y_train)) != 3:
        raise ValueError("Training data must contain all 3 classes.")

    # Balanced sample weights for XGBoost.
    xgb_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train,
    )

    class_counts = np.bincount(y_train, minlength=3)

    catboost_weights = (
        len(y_train) / (3 * class_counts)
    ).tolist()

    models = create_models()

    validation_results = {}
    candidate_paths = {}

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        start = time.time()

        if model_name == "XGBoost":
            model.fit(
                X_train,
                y_train,
                sample_weight=xgb_weights,
                verbose=False,
            )

        elif model_name == "CatBoost":
            model.set_params(
                class_weights=catboost_weights
            )
            model.fit(X_train, y_train)

        else:
            model.fit(X_train, y_train)

        elapsed = time.time() - start

        validation_predictions = model.predict(
            X_validation
        ).astype(int).ravel()

        metrics = calculate_metrics(
            y_validation,
            validation_predictions,
        )

        validation_results[model_name] = metrics

        model_path = (
            MODEL_DIR /
            f"{model_name.lower()}_{horizon}d.joblib"
        )

        joblib.dump(model, model_path)

        candidate_paths[model_name] = str(model_path)

        print(
            f"{model_name}: "
            f"Validation Accuracy={metrics['accuracy']:.4f}, "
            f"Balanced Accuracy={metrics['balanced_accuracy']:.4f}, "
            f"Macro-F1={metrics['macro_f1']:.4f}, "
            f"Time={elapsed:.1f}s"
        )

    # Majority-class baseline.
    majority_class = int(
        pd.Series(y_train).value_counts().idxmax()
    )

    baseline_predictions = np.full(
        len(y_validation),
        majority_class,
    )

    baseline_metrics = calculate_metrics(
        y_validation,
        baseline_predictions,
    )

    validation_results["MajorityBaseline"] = baseline_metrics

    print(
        "\nMajority baseline validation Macro-F1:",
        round(baseline_metrics["macro_f1"], 4),
    )

    # Select using validation macro-F1 only.
    best_model_name = max(
        models.keys(),
        key=lambda name: validation_results[name]["macro_f1"],
    )

    print(f"\nSelected model: {best_model_name}")

    # Evaluate only the selected candidate on untouched test data.
    best_model = joblib.load(
        candidate_paths[best_model_name]
    )

    test_predictions = best_model.predict(
        X_test
    ).astype(int).ravel()

    test_metrics = calculate_metrics(
        y_test,
        test_predictions,
    )

    test_baseline_predictions = np.full(
        len(y_test),
        majority_class,
    )

    test_baseline_metrics = calculate_metrics(
        y_test,
        test_baseline_predictions,
    )

    print("\nFINAL TEST RESULTS")
    print(
        f"Accuracy: {test_metrics['accuracy']:.4f}"
    )
    print(
        f"Balanced Accuracy: "
        f"{test_metrics['balanced_accuracy']:.4f}"
    )
    print(
        f"Macro-F1: {test_metrics['macro_f1']:.4f}"
    )
    print(
        f"Majority Baseline Accuracy: "
        f"{test_baseline_metrics['accuracy']:.4f}"
    )

    report = {
        "horizon": horizon,
        "features": feature_columns,
        "label_mapping": label_mapping,
        "training_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "validation_results": validation_results,
        "selected_model": best_model_name,
        "selected_model_path": candidate_paths[best_model_name],
        "test_results": test_metrics,
        "test_majority_baseline": test_baseline_metrics,
    }

    report_path = (
        REPORT_DIR /
        f"model_comparison_{horizon}d.json"
    )

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    print(f"Report saved: {report_path}")


def main():

    print("Starting CPU-based model training...")
    print("Final test data will only be used after validation selection.")

    for horizon in HORIZONS:
        train_horizon(horizon)

    print("\nAll horizon experiments completed.")
    print(f"Candidate models saved in: {MODEL_DIR}")


if __name__ == "__main__":
    main()

