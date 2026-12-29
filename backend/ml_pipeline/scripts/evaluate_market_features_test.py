
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../..")
)

DATA_DIR = os.path.join(
    BASE_DIR,
    "ml_pipeline/data/processed/binary_direction_experiment"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "ml_pipeline/models/binary_direction_candidates"
)

ORIGINAL_PATH = os.path.join(
    MODEL_DIR,
    "binary_5d_CatBoost_regime_candidate.joblib"
)

CANDIDATE_PATH = os.path.join(
    MODEL_DIR,
    "hyperparameter_experiments",
    "stage2_market_features_candidate.joblib"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "ml_pipeline/data/reports"
)

os.makedirs(REPORT_DIR, exist_ok=True)


def convert_labels(series):
    mapping = {
        "Downward": 0,
        "Upward": 1,
        0: 0,
        1: 1,
    }

    labels = series.map(mapping)

    if labels.isna().any():
        raise ValueError("Unknown target labels found.")

    return labels.astype(int)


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

    df["ABS_NIFTY_TREND"] = abs(
        df["NIFTY_Return_5D"]
    )

    df["VOLATILITY_TREND_STRENGTH"] = (
        df["Historical_Volatility"]
        * df["ABS_NIFTY_TREND"]
    )

    return df


def add_market_features(df):
    df = df.copy()

    df["NIFTY_MOMENTUM_10D"] = (
        df["NIFTY_Return_5D"] * 2
    )

    df["NIFTY_MOMENTUM_20D"] = (
        df["NIFTY_Return_20D"]
    )

    df["BANKNIFTY_MOMENTUM_10D"] = (
        df["BANKNIFTY_Return_5D"] * 2
    )

    df["STOCK_VS_NIFTY_5D"] = (
        df["Return_5D"] - df["NIFTY_Return_5D"]
    )

    df["STOCK_VS_NIFTY_20D"] = (
        df["Return_20D"] - df["NIFTY_Return_20D"]
    )

    df["STOCK_VS_BANKNIFTY_5D"] = (
        df["Return_5D"] - df["BANKNIFTY_Return_5D"]
    )

    df["ABS_NIFTY_RETURN_20D"] = abs(
        df["NIFTY_Return_20D"]
    )

    df["VIX_MOMENTUM_INTERACTION"] = (
        df["India_VIX_Change_5D"]
        * df["NIFTY_Return_5D"]
    )

    df["STOCK_NIFTY_MOMENTUM_INTERACTION"] = (
        df["Return_5D"]
        * df["NIFTY_Return_5D"]
    )

    df["STOCK_VOLATILITY_INTERACTION"] = (
        df["Return_5D"]
        * df["Historical_Volatility"]
    )

    return df


def evaluate_model(name, y_true, predictions, probabilities):

    result = {
        "Model": name,
        "Accuracy": accuracy_score(
            y_true, predictions
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "Macro_F1": f1_score(
            y_true,
            predictions,
            average="macro"
        ),
        "ROC_AUC": roc_auc_score(
            y_true, probabilities
        ),
    }

    print("\n" + "=" * 65)
    print(name)
    print("=" * 65)

    for metric, value in result.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(
        confusion_matrix(
            y_true,
            predictions
        )
    )

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            predictions,
            target_names=["Downward", "Upward"],
            zero_division=0
        )
    )

    return result


def main():

    print("Loading untouched test dataset...")

    test_path = os.path.join(
        DATA_DIR,
        "test_5d.csv"
    )

    test_df = pd.read_csv(test_path)

    original_package = joblib.load(ORIGINAL_PATH)
    candidate_package = joblib.load(CANDIDATE_PATH)

    low_cutoff = candidate_package[
        "low_volatility_cutoff"
    ]

    high_cutoff = candidate_package[
        "high_volatility_cutoff"
    ]

    # Reconstruct all required features
    test_df = add_regime_features(
        test_df,
        low_cutoff,
        high_cutoff
    )

    test_df = add_market_features(test_df)

    y_test = convert_labels(test_df["Target"])

    print("Test observations:", len(test_df))
    print("\nTest class distribution:")
    print(y_test.value_counts().sort_index())

    # Original model
    original_features = original_package["features"]

    X_test_original = (
        test_df[original_features].fillna(0)
    )

    original_model = original_package["model"]

    original_predictions = np.asarray(
        original_model.predict(X_test_original)
    ).reshape(-1).astype(int)

    original_probabilities = (
        original_model.predict_proba(
            X_test_original
        )[:, 1]
    )

    results = []

    results.append(
        evaluate_model(
            "ORIGINAL 35-FEATURE MODEL",
            y_test,
            original_predictions,
            original_probabilities
        )
    )

    # Expanded model
    expanded_features = candidate_package["features"]

    X_test_expanded = (
        test_df[expanded_features].fillna(0)
    )

    expanded_model = candidate_package["model"]

    expanded_predictions = np.asarray(
        expanded_model.predict(X_test_expanded)
    ).reshape(-1).astype(int)

    expanded_probabilities = (
        expanded_model.predict_proba(
            X_test_expanded
        )[:, 1]
    )

    results.append(
        evaluate_model(
            "EXPANDED 45-FEATURE MODEL",
            y_test,
            expanded_predictions,
            expanded_probabilities
        )
    )

    # Training-majority baseline
    train_df = pd.read_csv(
        os.path.join(DATA_DIR, "train_5d.csv")
    )

    y_train = convert_labels(train_df["Target"])

    majority_class = int(y_train.mode()[0])

    baseline_predictions = np.full(
        len(y_test),
        majority_class
    )

    baseline_probabilities = np.full(
        len(y_test),
        float(majority_class)
    )

    results.append(
        evaluate_model(
            "TRAINING-MAJORITY BASELINE",
            y_test,
            baseline_predictions,
            baseline_probabilities
        )
    )

    comparison = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("FINAL TEST COMPARISON")
    print("=" * 65)

    print(
        comparison.to_string(index=False)
    )

    report_path = os.path.join(
        REPORT_DIR,
        "stage2_market_features_test_comparison.csv"
    )

    comparison.to_csv(
        report_path,
        index=False
    )

    print("\nTest comparison saved:")
    print(report_path)

    print("\nTest evaluation completed.")
    print("No model was modified or promoted.")


if __name__ == "__main__":
    main()
