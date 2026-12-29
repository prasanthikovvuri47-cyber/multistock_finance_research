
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

EXPERIMENT_DIR = os.path.join(
    MODEL_DIR,
    "hyperparameter_experiments"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "ml_pipeline/data/reports"
)

os.makedirs(EXPERIMENT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

REGIME_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "binary_5d_CatBoost_regime_candidate.joblib"
)

EXPANDED_MODEL_PATH = os.path.join(
    EXPERIMENT_DIR,
    "stage2_market_features_candidate.joblib"
)

PURGE_DAYS = 5
RANDOM_SEED = 42


def load_package(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required model package not found: {path}"
        )

    package = joblib.load(path)

    if "model" not in package or "features" not in package:
        raise ValueError(
            f"Unexpected model package structure: {path}"
        )

    return package


def convert_target(series):
    mapping = {
        "Downward": 0,
        "Upward": 1,
        0: 0,
        1: 1,
    }

    result = series.map(mapping)

    if result.isna().any():
        raise ValueError(
            "Unknown target labels found in dataset."
        )

    return result.astype(int)


def add_features(df, low_cutoff, high_cutoff):
    df = df.copy()

    # Seven regime features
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

    # Ten additional market features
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
        df["Return_5D"] * df["NIFTY_Return_5D"]
    )

    df["STOCK_VOLATILITY_INTERACTION"] = (
        df["Return_5D"]
        * df["Historical_Volatility"]
    )

    return df


def clean_features(df, features):
    missing = [
        feature for feature in features
        if feature not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    result = df[features].copy()

    result = result.replace(
        [np.inf, -np.inf],
        np.nan
    )

    return result.fillna(0)


def calculate_metrics(model, X, y):
    predictions = model.predict(X).reshape(-1).astype(int)

    probabilities = model.predict_proba(X)[:, 1]

    return {
        "Accuracy": accuracy_score(y, predictions),
        "Balanced_Accuracy": balanced_accuracy_score(
            y, predictions
        ),
        "Macro_F1": f1_score(
            y, predictions, average="macro",
            zero_division=0
        ),
        "ROC_AUC": roc_auc_score(y, probabilities),
    }


def main():

    print("=" * 70)
    print("FEATURE ABLATION EXPERIMENT")
    print("=" * 70)

    # Load original and expanded model packages.
    original_package = load_package(REGIME_MODEL_PATH)
    expanded_package = load_package(EXPANDED_MODEL_PATH)

    original_features = original_package["features"]
    expanded_features = expanded_package["features"]

    original_model = original_package["model"]
    expanded_model = expanded_package["model"]

    print("Original feature count:", len(original_features))
    print("Expanded feature count:", len(expanded_features))

    # Use training and validation only.
    train = pd.read_csv(
        os.path.join(DATA_DIR, "train_5d.csv")
    )

    validation = pd.read_csv(
        os.path.join(DATA_DIR, "validation_5d.csv")
    )

    data = pd.concat(
        [train, validation],
        ignore_index=True
    )

    if "Date" not in data.columns:
        raise ValueError(
            "Dataset must contain a Date column."
        )

    if "Target" not in data.columns:
        raise ValueError(
            "Dataset must contain a Target column."
        )

    data["Date"] = pd.to_datetime(data["Date"])

    data = data.sort_values(
        "Date"
    ).reset_index(drop=True)

    data["Target"] = convert_target(
        data["Target"]
    )

    print("Total observations:", len(data))
    print("Unique dates:", data["Date"].nunique())

    # Remove rows with missing essential values.
    data = data.dropna(
        subset=["Date", "Historical_Volatility"]
    ).reset_index(drop=True)

    # Feature groups.
    additional_features = [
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

    # These three are exact mathematical duplicates
    # of existing original features.
    duplicate_features = [
        "NIFTY_MOMENTUM_10D",
        "NIFTY_MOMENTUM_20D",
        "BANKNIFTY_MOMENTUM_10D",
    ]

    useful_market_features = [
        "ABS_NIFTY_RETURN_20D",
        "VIX_MOMENTUM_INTERACTION",
    ]

    reduced_features = [
        feature
        for feature in expanded_features
        if feature not in duplicate_features
        and feature not in [
            "STOCK_VS_NIFTY_5D",
            "STOCK_VS_NIFTY_20D",
            "STOCK_VS_BANKNIFTY_5D",
            "STOCK_NIFTY_MOMENTUM_INTERACTION",
            "STOCK_VOLATILITY_INTERACTION",
        ]
    ]

    selected_features = list(dict.fromkeys(
        original_features + useful_market_features
    ))

    feature_sets = {
        "Original_35": original_features,
        "Original_35_Plus_2": selected_features,
        "Reduced_Features": reduced_features,
        "Expanded_45": expanded_features,
    }

    # Confirm feature availability.
    for name, features in feature_sets.items():
        missing = [
            feature for feature in features
            if feature not in expanded_features
        ]

        if missing:
            raise ValueError(
                f"{name} has unavailable features: {missing}"
            )

    print("\nFeature combinations:")

    for name, features in feature_sets.items():
        print(f"{name}: {len(features)} features")

    # Three chronological folds, matching the earlier
    # walk-forward market-feature experiment.
    folds = [
        (
            "2021-08-31",
            "2021-09-08",
            "2022-10-27",
        ),
        (
            "2022-10-27",
            "2022-11-04",
            "2023-12-26",
        ),
        (
            "2023-12-26",
            "2024-01-03",
            "2025-03-03",
        ),
    ]

    # Reuse training configuration from the expanded model.
    model_params = expanded_model.get_params()

    # Avoid using the previous model's fitted iteration count
    # as the new experiment's iteration limit.
    model_params["iterations"] = 800
    model_params["random_seed"] = RANDOM_SEED
    model_params["verbose"] = False
    model_params["allow_writing_files"] = False

    results = []

    for fold_number, (
        train_end,
        validation_start,
        validation_end,
    ) in enumerate(folds, start=1):

        print("\n" + "=" * 70)
        print(f"WALK-FORWARD FOLD {fold_number}")
        print("=" * 70)

        train_end = pd.Timestamp(train_end)
        validation_start = pd.Timestamp(validation_start)
        validation_end = pd.Timestamp(validation_end)

        fold_train = data[
            data["Date"] <= train_end
        ].copy()

        # Apply a five-calendar-day purge before validation.
        purge_start = validation_start - pd.Timedelta(
            days=PURGE_DAYS
        )

        fold_train = fold_train[
            fold_train["Date"] < purge_start
        ]

        fold_validation = data[
            (data["Date"] >= validation_start)
            & (data["Date"] <= validation_end)
        ].copy()

        if fold_train.empty or fold_validation.empty:
            raise ValueError(
                f"Empty data in fold {fold_number}"
            )

        # Derive regime cutoffs from this fold's training data.
        low_cutoff = fold_train[
            "Historical_Volatility"
        ].quantile(0.33)

        high_cutoff = fold_train[
            "Historical_Volatility"
        ].quantile(0.67)

        fold_train = add_features(
            fold_train,
            low_cutoff,
            high_cutoff
        )

        fold_validation = add_features(
            fold_validation,
            low_cutoff,
            high_cutoff
        )

        y_train = fold_train["Target"]
        y_validation = fold_validation["Target"]

        print(
            "Training period:",
            fold_train["Date"].min().date(),
            "to",
            fold_train["Date"].max().date()
        )

        print(
            "Validation period:",
            fold_validation["Date"].min().date(),
            "to",
            fold_validation["Date"].max().date()
        )

        print("Training rows:", len(fold_train))
        print("Validation rows:", len(fold_validation))

        for set_name, features in feature_sets.items():

            print("\nTraining:", set_name)

            X_train = clean_features(
                fold_train,
                features
            )

            X_validation = clean_features(
                fold_validation,
                features
            )

            model = CatBoostClassifier(
                **model_params
            )

            model.fit(
                X_train,
                y_train,
                eval_set=(X_validation, y_validation),
                early_stopping_rounds=100,
                verbose=False
            )

            metrics = calculate_metrics(
                model,
                X_validation,
                y_validation
            )

            row = {
                "Fold": fold_number,
                "Feature_Set": set_name,
                "Feature_Count": len(features),
                "Training_Rows": len(fold_train),
                "Validation_Rows": len(fold_validation),
                "Best_Iteration": model.get_best_iteration(),
                **metrics,
            }

            results.append(row)

            print(
                f"Accuracy: {metrics['Accuracy']:.4f}"
            )

            print(
                f"Balanced Accuracy: "
                f"{metrics['Balanced_Accuracy']:.4f}"
            )

            print(
                f"Macro-F1: {metrics['Macro_F1']:.4f}"
            )

            print(
                f"ROC-AUC: {metrics['ROC_AUC']:.4f}"
            )

    # Save fold-level results.
    results_df = pd.DataFrame(results)

    fold_report = os.path.join(
        REPORT_DIR,
        "feature_ablation_walk_forward_results.csv"
    )

    results_df.to_csv(
        fold_report,
        index=False
    )

    # Calculate mean performance across folds.
    metrics_columns = [
        "Accuracy",
        "Balanced_Accuracy",
        "Macro_F1",
        "ROC_AUC",
    ]

    summary = (
        results_df.groupby("Feature_Set")[
            metrics_columns
        ].mean().reset_index()
    )

    feature_counts = (
        results_df.groupby("Feature_Set")[
            "Feature_Count"
        ].first().reset_index()
    )

    summary = summary.merge(
        feature_counts,
        on="Feature_Set"
    )

    summary = summary.sort_values(
        "Macro_F1",
        ascending=False
    )

    summary_report = os.path.join(
        REPORT_DIR,
        "feature_ablation_walk_forward_summary.csv"
    )

    summary.to_csv(
        summary_report,
        index=False
    )

    print("\n" + "=" * 70)
    print("FEATURE ABLATION FINAL COMPARISON")
    print("=" * 70)

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    print("\nReports saved:")
    print(fold_report)
    print(summary_report)

    print("\nFeature ablation experiment completed.")
    print("Production model was not modified.")
    print("Test dataset was not used.")
    print("No candidate was promoted automatically.")


if __name__ == "__main__":
    main()
