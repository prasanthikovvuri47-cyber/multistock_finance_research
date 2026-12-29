import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from catboost import CatBoostClassifier

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    BASE_DIR
    / "ml_pipeline"
    / "data"
    / "processed"
    / "binary_direction_experiment"
)

OUTPUT_DIR = (
    BASE_DIR
    / "ml_pipeline"
    / "data"
    / "reports"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZON = "5d"

TRAIN_FILE = DATA_DIR / f"train_{HORIZON}.csv"
VALIDATION_FILE = DATA_DIR / f"validation_{HORIZON}.csv"

TARGET = "Target"

DATE_COLUMN = "Date"

ID_COLUMNS = [
    "Date",
    "Symbol",
    "Stock",
    "Ticker",
    "Target",
    "Future_Return",
    "target",
]

THRESHOLDS = np.arange(0.40, 0.61, 0.01)

RANDOM_SEED = 42


def load_data():
    train = pd.read_csv(TRAIN_FILE)
    validation = pd.read_csv(VALIDATION_FILE)

    print("Training shape:", train.shape)
    print("Validation shape:", validation.shape)

    return train, validation


def find_target_column(df):
    candidates = [
        "Target",
        "target",
        "Direction",
        "direction",
        "Label",
        "label",
    ]

    for column in candidates:
        if column in df.columns:
            return column

    raise ValueError("Target column not found.")


def prepare_target(series):
    if pd.api.types.is_numeric_dtype(series):
        values = set(series.dropna().unique())

        if values.issubset({0, 1}):
            return series.astype(int)

    mapping = {
        "Down": 0,
        "Downward": 0,
        "down": 0,
        "downward": 0,
        "Up": 1,
        "Upward": 1,
        "up": 1,
        "upward": 1,
    }

    result = series.map(mapping)

    if result.isna().any():
        raise ValueError(
            f"Unexpected target labels: {series.unique()}"
        )

    return result.astype(int)


def prepare_features(train, validation, target_column):
    excluded = set(ID_COLUMNS)
    excluded.add(target_column)

    feature_columns = [
        column
        for column in train.columns
        if column not in excluded
        and pd.api.types.is_numeric_dtype(train[column])
    ]

    if not feature_columns:
        raise ValueError("No numeric feature columns found.")

    X_train = train[feature_columns].copy()
    X_validation = validation[feature_columns].copy()

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_validation = X_validation.replace([np.inf, -np.inf], np.nan)

    medians = X_train.median()

    X_train = X_train.fillna(medians)
    X_validation = X_validation.fillna(medians)

    y_train = prepare_target(train[target_column])
    y_validation = prepare_target(validation[target_column])

    return X_train, X_validation, y_train, y_validation, feature_columns


def get_metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)

    return {
        "threshold": round(float(threshold), 3),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "macro_f1": float(
            f1_score(y_true, predictions, average="macro")
        ),
        "roc_auc": float(
            roc_auc_score(y_true, probabilities)
        ),
    }


def select_threshold(y_true, probabilities):
    results = []

    for threshold in THRESHOLDS:
        metrics = get_metrics(
            y_true,
            probabilities,
            threshold,
        )

        results.append(metrics)

    results_df = pd.DataFrame(results)

    # Macro-F1 is the threshold selection metric.
    best_index = results_df["macro_f1"].idxmax()

    return (
        float(results_df.loc[best_index, "threshold"]),
        results_df,
    )


def train_model(X_train, y_train, X_validation, y_validation):
    model = CatBoostClassifier(
        iterations=1200,
        depth=6,
        learning_rate=0.03,
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=RANDOM_SEED,
        verbose=False,
        allow_writing_files=False,
        early_stopping_rounds=100,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_validation, y_validation),
        verbose=False,
    )

    return model


def main():
    print("\nNested Prediction Threshold Optimization")
    print("=" * 60)

    train, validation = load_data()

    target_column = find_target_column(train)

    if target_column not in validation.columns:
        raise ValueError("Target column missing in validation data.")

    train_dates = pd.to_datetime(train[DATE_COLUMN])
    validation_dates = pd.to_datetime(validation[DATE_COLUMN])

    unique_dates = sorted(validation_dates.dropna().unique())

    if len(unique_dates) < 4:
        raise ValueError(
            "Not enough validation dates for nested evaluation."
        )

    # Chronological inner/outer split.
    split_index = int(len(unique_dates) * 0.65)

    inner_dates = set(unique_dates[:split_index])
    outer_dates = set(unique_dates[split_index:])

    inner_train = train.copy()

    inner_validation = validation[
        validation_dates.isin(inner_dates)
    ].copy()

    outer_validation = validation[
        pd.to_datetime(validation[DATE_COLUMN]).isin(outer_dates)
    ].copy()

    print("\nInner training rows:", len(inner_train))
    print("Inner validation rows:", len(inner_validation))
    print("Outer validation rows:", len(outer_validation))

    if inner_validation.empty or outer_validation.empty:
        raise ValueError("Inner or outer validation is empty.")

    # --------------------------------------------------
    # Step 1: Train using training data and inner validation.
    # --------------------------------------------------

    X_train, X_inner, y_train, y_inner, features = prepare_features(
        inner_train,
        inner_validation,
        target_column,
    )

    print("\nFeatures used:", len(features))

    model = train_model(
        X_train,
        y_train,
        X_inner,
        y_inner,
    )

    inner_probabilities = model.predict_proba(X_inner)[:, 1]

    selected_threshold, threshold_results = select_threshold(
        y_inner,
        inner_probabilities,
    )

    print("\nSelected threshold:", selected_threshold)

    threshold_results.to_csv(
        OUTPUT_DIR / "threshold_optimization_inner_results.csv",
        index=False,
    )

    # --------------------------------------------------
    # Step 2: Evaluate selected threshold on outer data.
    # --------------------------------------------------

    X_outer = outer_validation[features].copy()

    X_outer = X_outer.replace([np.inf, -np.inf], np.nan)
    X_outer = X_outer.fillna(X_train.median())

    y_outer = prepare_target(
        outer_validation[target_column]
    )

    outer_probabilities = model.predict_proba(X_outer)[:, 1]

    selected_metrics = get_metrics(
        y_outer,
        outer_probabilities,
        selected_threshold,
    )

    default_metrics = get_metrics(
        y_outer,
        outer_probabilities,
        0.50,
    )

    majority_class = int(y_train.value_counts().idxmax())

    majority_predictions = np.full(
        len(y_outer),
        majority_class,
    )

    baseline_metrics = {
        "accuracy": float(
            accuracy_score(y_outer, majority_predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_outer, majority_predictions)
        ),
        "macro_f1": float(
            f1_score(
                y_outer,
                majority_predictions,
                average="macro",
            )
        ),
    }

    # --------------------------------------------------
    # Step 3: Display results.
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("OUTER VALIDATION RESULTS")
    print("=" * 60)

    print("\nSelected threshold results:")
    print(json.dumps(selected_metrics, indent=4))

    print("\nDefault threshold (0.50):")
    print(json.dumps(default_metrics, indent=4))

    print("\nTraining majority baseline:")
    print(json.dumps(baseline_metrics, indent=4))

    report = {
        "horizon": HORIZON,
        "feature_count": len(features),
        "inner_training_rows": len(inner_train),
        "inner_validation_rows": len(inner_validation),
        "outer_validation_rows": len(outer_validation),
        "selected_threshold": selected_threshold,
        "selected_threshold_metrics": selected_metrics,
        "default_threshold_metrics": default_metrics,
        "majority_baseline": baseline_metrics,
        "best_iteration": int(model.get_best_iteration()),
        "features": features,
    }

    report_path = (
        OUTPUT_DIR / "nested_threshold_optimization_report.json"
    )

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    print("\nReport saved:", report_path)

    print("\nThreshold experiment completed.")
    print("Do not promote a model based on this experiment alone.")


if __name__ == "__main__":
    main()