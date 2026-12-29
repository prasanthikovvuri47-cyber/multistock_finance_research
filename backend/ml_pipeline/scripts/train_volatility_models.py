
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
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.utils.class_weight import compute_sample_weight

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier


BASE = Path(__file__).resolve().parents[1]

DATA_DIR = BASE / "data/processed/volatility_experiment"
MODEL_DIR = BASE / "models/volatility_candidates"
REPORT_DIR = BASE / "data/reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [5, 10, 20]
RANDOM_STATE = 42

LABELS = ["Downward", "Sideways", "Upward"]

MAPPING = {
    "Downward": 0,
    "Sideways": 1,
    "Upward": 2,
}


def metrics(y_true, predictions):
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "macro_f1": float(
            f1_score(y_true, predictions, average="macro")
        ),
        "confusion_matrix": confusion_matrix(
            y_true, predictions, labels=[0, 1, 2]
        ).tolist(),
        "classification_report": classification_report(
            y_true,
            predictions,
            labels=[0, 1, 2],
            target_names=LABELS,
            output_dict=True,
            zero_division=0,
        ),
    }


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


def load_split(name, horizon):

    path = DATA_DIR / f"{name}_{horizon}d.csv"

    return pd.read_csv(path)


def train_horizon(horizon):

    print("\n" + "=" * 60)
    print(f"VOLATILITY EXPERIMENT: {horizon}-DAY")
    print("=" * 60)

    train = load_split("train", horizon)
    validation = load_split("validation", horizon)
    test = load_split("test", horizon)

    excluded = {
        "Date", "Symbol", "Open", "High", "Low",
        "Close", "Volume", "Future_Return",
        "Target", "Horizon",
    }

    features = [
        c for c in train.columns if c not in excluded
    ]

    X_train = train[features].astype(np.float32)
    X_val = validation[features].astype(np.float32)
    X_test = test[features].astype(np.float32)

    for name, X in [
        ("train", X_train),
        ("validation", X_val),
        ("test", X_test),
    ]:
        if not np.isfinite(X.to_numpy()).all():
            raise ValueError(f"Invalid features in {name}")

    y_train = train["Target"].map(MAPPING).to_numpy()
    y_val = validation["Target"].map(MAPPING).to_numpy()
    y_test = test["Target"].map(MAPPING).to_numpy()

    if np.isnan(y_train).any():
        raise ValueError("Unknown training labels")

    weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train,
    )

    counts = np.bincount(y_train, minlength=3)
    cat_weights = (
        len(y_train) / (3 * counts)
    ).tolist()

    results = {}
    models = create_models()

    for model_name, model in models.items():

        print(f"\nTraining {model_name}...")

        start = time.time()

        if model_name == "XGBoost":
            model.fit(
                X_train,
                y_train,
                sample_weight=weights,
                verbose=False,
            )

        elif model_name == "CatBoost":
            model.set_params(class_weights=cat_weights)
            model.fit(X_train, y_train)

        else:
            model.fit(X_train, y_train)

        elapsed = time.time() - start

        val_predictions = (
            model.predict(X_val).astype(int).ravel()
        )

        val_metrics = metrics(y_val, val_predictions)

        model_path = (
            MODEL_DIR /
            f"{model_name.lower()}_{horizon}d.joblib"
        )

        joblib.dump(model, model_path)

        results[model_name] = {
            "validation": val_metrics,
            "model_path": str(model_path),
            "training_seconds": round(elapsed, 2),
        }

        print(
            f"{model_name}: "
            f"Accuracy={val_metrics['accuracy']:.4f}, "
            f"Balanced Accuracy={val_metrics['balanced_accuracy']:.4f}, "
            f"Macro-F1={val_metrics['macro_f1']:.4f}"
        )

    # Validation-only model selection.
    best_name = max(
        models,
        key=lambda name: results[name]["validation"]["macro_f1"],
    )

    print(f"\nSelected model: {best_name}")

    best_model = joblib.load(
        results[best_name]["model_path"]
    )

    test_predictions = (
        best_model.predict(X_test).astype(int).ravel()
    )

    test_metrics = metrics(y_test, test_predictions)

    # Test-set majority baseline uses training majority class.
    majority_class = int(
        pd.Series(y_train).value_counts().idxmax()
    )

    baseline_predictions = np.full(
        len(y_test), majority_class
    )

    baseline_metrics = metrics(
        y_test, baseline_predictions
    )

    print("\nFINAL TEST RESULTS")
    print("Accuracy:", round(test_metrics["accuracy"], 4))
    print(
        "Balanced Accuracy:",
        round(test_metrics["balanced_accuracy"], 4)
    )
    print("Macro-F1:", round(test_metrics["macro_f1"], 4))
    print(
        "Baseline Accuracy:",
        round(baseline_metrics["accuracy"], 4)
    )
    print(
        "Baseline Macro-F1:",
        round(baseline_metrics["macro_f1"], 4)
    )

    report = {
        "horizon": horizon,
        "label_method": "volatility_adjusted",
        "multiplier": 0.5,
        "features": features,
        "validation_results": results,
        "selected_model": best_name,
        "test_results": test_metrics,
        "test_majority_baseline": baseline_metrics,
    }

    output = REPORT_DIR / f"volatility_comparison_{horizon}d.json"

    with open(output, "w") as f:
        json.dump(report, f, indent=4)

    print("Report saved:", output)


def main():

    print("Starting volatility-adjusted model experiments.")

    for horizon in HORIZONS:
        train_horizon(horizon)

    print("\nAll volatility experiments completed.")


if __name__ == "__main__":
    main()
