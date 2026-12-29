
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report,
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

ORIGINAL_PATH = os.path.join(
    MODEL_DIR, "binary_5d_CatBoost_regime_candidate.joblib"
)

CANDIDATE_PATH = os.path.join(
    MODEL_DIR,
    "hyperparameter_experiments",
    "stage2_catboost_depth4_lr005_l2_5.joblib",
)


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
        df["Historical_Volatility"] * df["ABS_NIFTY_TREND"]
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


def evaluate_model(name, y_true, predictions, probabilities):
    print("\n" + "=" * 60)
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

    if len(np.unique(y_true)) == 2:
        print(
            "ROC AUC:",
            round(roc_auc_score(y_true, probabilities), 4),
        )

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
    print("Loading untouched 5-day test data...")

    test_path = os.path.join(DATA_DIR, "test_5d.csv")
    test_df = pd.read_csv(test_path)

    original_package = joblib.load(ORIGINAL_PATH)
    candidate_package = joblib.load(CANDIDATE_PATH)

    features = candidate_package["features"]

    low_cutoff = candidate_package["low_volatility_cutoff"]
    high_cutoff = candidate_package["high_volatility_cutoff"]

    test_df = add_regime_features(
        test_df, low_cutoff, high_cutoff
    )

    X_test = test_df[features].fillna(0)
    y_test = convert_labels(test_df["Target"])

    print("Test observations:", len(X_test))
    print("\nTest class distribution:")
    print(y_test.value_counts().sort_index())

    # Training-majority baseline
    train_df = pd.read_csv(
        os.path.join(DATA_DIR, "train_5d.csv")
    )
    y_train = convert_labels(train_df["Target"])
    majority_class = int(y_train.mode()[0])

    baseline_predictions = np.full(
        len(y_test), majority_class
    )
    baseline_probabilities = np.full(
        len(y_test), float(majority_class)
    )

    evaluate_model(
        "TRAINING-MAJORITY BASELINE",
        y_test,
        baseline_predictions,
        baseline_probabilities,
    )

    # Original model
    original_model = original_package["model"]

    original_predictions = np.asarray(
        original_model.predict(X_test)
    ).reshape(-1).astype(int)

    original_probabilities = original_model.predict_proba(
        X_test
    )[:, 1]

    evaluate_model(
        "ORIGINAL REGIME-AWARE CATBOOST",
        y_test,
        original_predictions,
        original_probabilities,
    )

    # New frozen candidate
    candidate_model = candidate_package["model"]

    candidate_predictions = np.asarray(
        candidate_model.predict(X_test)
    ).reshape(-1).astype(int)

    candidate_probabilities = candidate_model.predict_proba(
        X_test
    )[:, 1]

    evaluate_model(
        "NEW CATBOOST HYPERPARAMETER CANDIDATE",
        y_test,
        candidate_predictions,
        candidate_probabilities,
    )

    # Compare models
    results = []

    for name, predictions, probabilities in [
        ("Majority baseline", baseline_predictions, baseline_probabilities),
        ("Original model", original_predictions, original_probabilities),
        ("New candidate", candidate_predictions, candidate_probabilities),
    ]:
        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Balanced Accuracy": balanced_accuracy_score(
                y_test, predictions
            ),
            "Macro F1": f1_score(
                y_test, predictions, average="macro"
            ),
            "ROC AUC": roc_auc_score(y_test, probabilities),
        })

    comparison = pd.DataFrame(results)

    print("\n" + "=" * 60)
    print("FINAL TEST COMPARISON")
    print("=" * 60)
    print(comparison.to_string(index=False))

    report_dir = os.path.join(
        BASE_DIR, "ml_pipeline/data/reports"
    )
    os.makedirs(report_dir, exist_ok=True)

    report_path = os.path.join(
        report_dir, "stage2_candidate_test_comparison.csv"
    )

    comparison.to_csv(report_path, index=False)

    print("\nComparison saved to:")
    print(report_path)

    print("\nTest evaluation completed.")
    print("No model was modified or promoted.")


if __name__ == "__main__":
    main()
