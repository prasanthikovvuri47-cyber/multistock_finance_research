
import os
import joblib
import numpy as np
import pandas as pd

from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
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

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "binary_5d_CatBoost_regime_candidate.joblib"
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
        df["Historical_Volatility"] * df["NIFTY_Return_5D"]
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

    required = [
        "NIFTY_Return_5D",
        "NIFTY_Return_20D",
        "BANKNIFTY_Return_5D",
        "Historical_Volatility",
        "Return_5D",
        "Return_20D",
        "India_VIX_Change_5D",
    ]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Required source columns missing: {missing}"
        )

    # Market momentum
    # These are transformations of existing return features.
    df["NIFTY_MOMENTUM_10D"] = (
        df["NIFTY_Return_5D"] * 2
    )

    df["NIFTY_MOMENTUM_20D"] = (
        df["NIFTY_Return_20D"]
    )

    df["BANKNIFTY_MOMENTUM_10D"] = (
        df["BANKNIFTY_Return_5D"] * 2
    )

    # Relative stock strength against market indices
    df["STOCK_VS_NIFTY_5D"] = (
        df["Return_5D"] - df["NIFTY_Return_5D"]
    )

    df["STOCK_VS_NIFTY_20D"] = (
        df["Return_20D"] - df["NIFTY_Return_20D"]
    )

    df["STOCK_VS_BANKNIFTY_5D"] = (
        df["Return_5D"] - df["BANKNIFTY_Return_5D"]
    )

    # Market volatility context
    df["ABS_NIFTY_RETURN_20D"] = abs(
        df["NIFTY_Return_20D"]
    )

    df["VIX_MOMENTUM_INTERACTION"] = (
        df["India_VIX_Change_5D"]
        * df["NIFTY_Return_5D"]
    )

    # Stock-market momentum interactions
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

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    for metric, value in result.items():
        if metric != "Model":
            print(f"{metric}: {value:.4f}")

    return result


def main():

    print("Loading training and validation datasets...")

    train_df = pd.read_csv(
        os.path.join(DATA_DIR, "train_5d.csv")
    )

    val_df = pd.read_csv(
        os.path.join(DATA_DIR, "validation_5d.csv")
    )

    package = joblib.load(MODEL_PATH)

    original_features = package["features"]

    low_cutoff = package.get(
        "low_volatility_cutoff",
        0.21259098440780533
    )

    high_cutoff = package.get(
        "high_volatility_cutoff",
        0.3000850758107401
    )

    # Add original regime features
    train_df = add_regime_features(
        train_df,
        low_cutoff,
        high_cutoff
    )

    val_df = add_regime_features(
        val_df,
        low_cutoff,
        high_cutoff
    )

    # Add additional market features
    train_df = add_market_features(train_df)
    val_df = add_market_features(val_df)

    new_features = [
        "NIFTY_MOMENTUM_10D",
        "NIFTY_MOMENTUM_20D",
        "BANKNIFTY_MOMENTUM_10D",
        "STOCK_VS_NIFTY_5D",
        "STOCK_VS_NIFTY_20D",
        "STOCK_VS_BANKNIFTY_5D",
        "ABS_NIFTY_RETURN_20D",
        "VIX_MOMENTUM_INTERACTION",
        "STOCK_NIFTY_MOMENTUM_INTERACTION",
        "STOCK_VOLATILITY_INTERACTION",
    ]

    expanded_features = (
        original_features + new_features
    )

    print("Original feature count:", len(original_features))
    print("New feature count:", len(new_features))
    print("Expanded feature count:", len(expanded_features))

    X_train_original = (
        train_df[original_features].fillna(0)
    )

    X_val_original = (
        val_df[original_features].fillna(0)
    )

    X_train_expanded = (
        train_df[expanded_features].fillna(0)
    )

    X_val_expanded = (
        val_df[expanded_features].fillna(0)
    )

    y_train = convert_labels(train_df["Target"])
    y_val = convert_labels(val_df["Target"])

    # Original model
    print("\nEvaluating original model...")

    original_model = package["model"]

    original_predictions = np.asarray(
        original_model.predict(X_val_original)
    ).reshape(-1).astype(int)

    original_probabilities = (
        original_model.predict_proba(X_val_original)[:, 1]
    )

    results = []

    results.append(
        evaluate_model(
            "Original 35-feature model",
            y_val,
            original_predictions,
            original_probabilities
        )
    )

    # Expanded model
    print("\nTraining expanded market-feature model...")

    params = original_model.get_params()

    expanded_model = CatBoostClassifier(
        iterations=params.get("iterations", 800),
        depth=params.get("depth", 6),
        learning_rate=params.get("learning_rate", 0.03),
        l2_leaf_reg=params.get("l2_leaf_reg", 3),
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=42,
        verbose=100,
        early_stopping_rounds=100,
        allow_writing_files=False,
    )

    expanded_model.fit(
        X_train_expanded,
        y_train,
        eval_set=(X_val_expanded, y_val),
        use_best_model=True
    )

    expanded_predictions = np.asarray(
        expanded_model.predict(X_val_expanded)
    ).reshape(-1).astype(int)

    expanded_probabilities = (
        expanded_model.predict_proba(X_val_expanded)[:, 1]
    )

    results.append(
        evaluate_model(
            "Expanded market-feature model",
            y_val,
            expanded_predictions,
            expanded_probabilities
        )
    )

    print(
        "\nExpanded model best iteration:",
        expanded_model.get_best_iteration()
    )

    comparison = pd.DataFrame(results)

    print("\nFINAL MODEL COMPARISON")
    print(comparison.to_string(index=False))

    report_path = os.path.join(
        REPORT_DIR,
        "stage2_market_feature_experiment.csv"
    )

    comparison.to_csv(
        report_path,
        index=False
    )

    print("\nComparison report saved:")
    print(report_path)

    # Save candidate separately
    candidate_dir = os.path.join(
        MODEL_DIR,
        "hyperparameter_experiments"
    )

    os.makedirs(candidate_dir, exist_ok=True)

    candidate_path = os.path.join(
        candidate_dir,
        "stage2_market_features_candidate.joblib"
    )

    candidate_package = {
        "model": expanded_model,
        "features": expanded_features,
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
        "experiment": "additional_market_features",
    }

    joblib.dump(
        candidate_package,
        candidate_path
    )

    print("\nExperimental candidate saved:")
    print(candidate_path)

    print("\nOriginal model was not modified.")
    print("Test dataset was not used.")
    print("\nExperiment completed successfully.")


if __name__ == "__main__":
    main()
