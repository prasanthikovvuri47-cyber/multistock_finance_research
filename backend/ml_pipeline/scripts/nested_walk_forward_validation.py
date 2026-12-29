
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

os.makedirs(REPORT_DIR, exist_ok=True)

ORIGINAL_PACKAGE_PATH = os.path.join(
    MODEL_DIR,
    "binary_5d_CatBoost_regime_candidate.joblib"
)

EXPANDED_PACKAGE_PATH = os.path.join(
    EXPERIMENT_DIR,
    "stage2_market_features_candidate.joblib"
)

SEED = 42

PURGE_DAYS = 5
INNER_VALIDATION_DAYS = 180
INNER_PURGE_DAYS = 5

MAX_ITERATIONS = 800
EARLY_STOPPING_ROUNDS = 100

FOLDS = [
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


def load_package(path):

    if not os.path.exists(path):
        raise FileNotFoundError(path)

    package = joblib.load(path)

    if "features" not in package:
        raise ValueError(
            f"Feature list missing in {path}"
        )

    if "model" not in package:
        raise ValueError(
            f"Model missing in {path}"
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
            "Unknown target labels detected."
        )

    return result.astype(int)


def add_features(df, low, high):

    df = df.copy()

    # Regime features
    df["REGIME_LOW_VOL"] = (
        df["Historical_Volatility"] <= low
    ).astype(int)

    df["REGIME_HIGH_VOL"] = (
        df["Historical_Volatility"] >= high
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

    # Market features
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
            f"Missing columns: {missing}"
        )

    return (
        df[features]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )


def calculate_metrics(y, pred, prob):

    return {
        "Accuracy": accuracy_score(y, pred),

        "Balanced_Accuracy": balanced_accuracy_score(
            y, pred
        ),

        "Macro_F1": f1_score(
            y,
            pred,
            average="macro",
            zero_division=0
        ),

        "ROC_AUC": roc_auc_score(
            y, prob
        ) if len(np.unique(y)) == 2 else np.nan,
    }


def build_model(params):

    model_params = params.copy()

    model_params["iterations"] = MAX_ITERATIONS
    model_params["random_seed"] = SEED
    model_params["verbose"] = False
    model_params["allow_writing_files"] = False

    return CatBoostClassifier(**model_params)


def get_date_range(df):

    return (
        df["Date"].min(),
        df["Date"].max()
    )


def main():

    print("=" * 75)
    print("NESTED WALK-FORWARD VALIDATION")
    print("=" * 75)

    original_package = load_package(
        ORIGINAL_PACKAGE_PATH
    )

    expanded_package = load_package(
        EXPANDED_PACKAGE_PATH
    )

    original_features = original_package["features"]
    expanded_features = expanded_package["features"]

    params = expanded_package["model"].get_params()

    print("Original features:", len(original_features))
    print("Expanded features:", len(expanded_features))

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

    data["Date"] = pd.to_datetime(data["Date"])

    data["Target"] = convert_target(
        data["Target"]
    )

    data = data.dropna(
        subset=["Date", "Historical_Volatility"]
    )

    data = data.sort_values(
        "Date"
    ).reset_index(drop=True)

    print("Total rows:", len(data))
    print("Unique dates:", data["Date"].nunique())

    feature_sets = {
        "Original_35": original_features,
        "Expanded_45": expanded_features,
    }

    all_results = []

    for fold_number, (
        outer_train_end,
        outer_val_start,
        outer_val_end,
    ) in enumerate(FOLDS, start=1):

        print("\n" + "=" * 75)
        print(f"OUTER FOLD {fold_number}")
        print("=" * 75)

        outer_train_end = pd.Timestamp(
            outer_train_end
        )

        outer_val_start = pd.Timestamp(
            outer_val_start
        )

        outer_val_end = pd.Timestamp(
            outer_val_end
        )

        outer_train = data[
            data["Date"] <= outer_train_end
        ].copy()

        # Outer purge.
        outer_purge_start = (
            outer_val_start
            - pd.Timedelta(days=PURGE_DAYS)
        )

        outer_train = outer_train[
            outer_train["Date"] < outer_purge_start
        ]

        outer_validation = data[
            (data["Date"] >= outer_val_start)
            & (data["Date"] <= outer_val_end)
        ].copy()

        # Inner validation is the final 180 calendar days
        # of the outer training period.
        inner_val_end = outer_train["Date"].max()

        inner_val_start = (
            inner_val_end
            - pd.Timedelta(days=INNER_VALIDATION_DAYS)
        )

        inner_purge_start = (
            inner_val_start
            - pd.Timedelta(days=INNER_PURGE_DAYS)
        )

        inner_train = outer_train[
            outer_train["Date"] < inner_purge_start
        ].copy()

        inner_validation = outer_train[
            (outer_train["Date"] >= inner_val_start)
            & (outer_train["Date"] <= inner_val_end)
        ].copy()

        if (
            inner_train.empty
            or inner_validation.empty
            or outer_validation.empty
        ):
            raise ValueError(
                f"Empty split in fold {fold_number}"
            )

        print(
            "Inner training:",
            get_date_range(inner_train)
        )

        print(
            "Inner validation:",
            get_date_range(inner_validation)
        )

        print(
            "Outer validation:",
            get_date_range(outer_validation)
        )

        print(
            "Rows:",
            len(inner_train),
            len(inner_validation),
            len(outer_validation)
        )

        # Calculate regime cutoffs from inner training only.
        low = inner_train[
            "Historical_Volatility"
        ].quantile(0.33)

        high = inner_train[
            "Historical_Volatility"
        ].quantile(0.67)

        inner_train = add_features(
            inner_train, low, high
        )

        inner_validation = add_features(
            inner_validation, low, high
        )

        outer_validation = add_features(
            outer_validation, low, high
        )

        y_inner_train = inner_train["Target"]

        y_inner_validation = inner_validation["Target"]

        y_outer = outer_validation["Target"]

        for set_name, features in feature_sets.items():

            print("\nTraining:", set_name)

            X_inner_train = clean_features(
                inner_train,
                features
            )

            X_inner_validation = clean_features(
                inner_validation,
                features
            )

            X_outer = clean_features(
                outer_validation,
                features
            )

            model = build_model(params)

            model.fit(
                X_inner_train,
                y_inner_train,
                eval_set=(
                    X_inner_validation,
                    y_inner_validation
                ),
                early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                verbose=False
            )

            best_iteration = model.get_best_iteration()

            # Retrain using all outer training data,
            # using the inner-selected iteration count.
            selected_iterations = max(
                1,
                best_iteration + 1
            )

            outer_low = outer_train[
                "Historical_Volatility"
            ].quantile(0.33)

            outer_high = outer_train[
                "Historical_Volatility"
            ].quantile(0.67)

            full_outer_train = add_features(
                outer_train,
                outer_low,
                outer_high
            )

            full_outer_validation = add_features(
                outer_validation.drop(
                    columns=[
                        column for column in [
                            "REGIME_LOW_VOL",
                            "REGIME_HIGH_VOL",
                            "REGIME_POSITIVE_NIFTY",
                            "REGIME_NEGATIVE_NIFTY",
                            "VOL_NIFTY_INTERACTION",
                            "ABS_NIFTY_TREND",
                            "VOLATILITY_TREND_STRENGTH",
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
                        if column in outer_validation.columns
                    ]
                ),
                outer_low,
                outer_high
            )

            final_model_params = params.copy()

            final_model_params["iterations"] = (
                selected_iterations
            )

            final_model_params["random_seed"] = SEED
            final_model_params["verbose"] = False
            final_model_params["allow_writing_files"] = False

            final_model = CatBoostClassifier(
                **final_model_params
            )

            X_full_train = clean_features(
                full_outer_train,
                features
            )

            X_final_validation = clean_features(
                full_outer_validation,
                features
            )

            final_model.fit(
                X_full_train,
                full_outer_train["Target"],
                verbose=False
            )

            predictions = (
                final_model.predict(
                    X_final_validation
                ).reshape(-1).astype(int)
            )

            probabilities = final_model.predict_proba(
                X_final_validation
            )[:, 1]

            metrics = calculate_metrics(
                y_outer,
                predictions,
                probabilities
            )

            print("Selected iterations:", selected_iterations)
            print("Outer validation metrics:", metrics)

            all_results.append({
                "Fold": fold_number,
                "Feature_Set": set_name,
                "Feature_Count": len(features),
                "Selected_Iterations": selected_iterations,
                **metrics,
            })

        # Majority baseline calculated from outer training.
        majority = int(
            outer_train["Target"].mode().iloc[0]
        )

        majority_predictions = np.full(
            len(y_outer),
            majority
        )

        majority_probabilities = np.full(
            len(y_outer),
            outer_train["Target"].mean()
        )

        majority_metrics = calculate_metrics(
            y_outer,
            majority_predictions,
            majority_probabilities
        )

        all_results.append({
            "Fold": fold_number,
            "Feature_Set": "Majority_Baseline",
            "Feature_Count": 0,
            "Selected_Iterations": 0,
            **majority_metrics,
        })

        print(
            "\nMajority baseline:",
            majority_metrics
        )

    # Save results.
    results_df = pd.DataFrame(all_results)

    fold_path = os.path.join(
        REPORT_DIR,
        "nested_walk_forward_fold_results.csv"
    )

    results_df.to_csv(
        fold_path,
        index=False
    )

    summary = (
        results_df.groupby("Feature_Set")[
            [
                "Accuracy",
                "Balanced_Accuracy",
                "Macro_F1",
                "ROC_AUC",
            ]
        ].mean().reset_index()
    )

    summary_path = os.path.join(
        REPORT_DIR,
        "nested_walk_forward_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 75)
    print("NESTED WALK-FORWARD SUMMARY")
    print("=" * 75)

    print(
        summary.round(4).to_string(
            index=False
        )
    )

    print("\nReports saved:")
    print(fold_path)
    print(summary_path)

    print("\nNested validation completed.")
    print("Test dataset was not used.")
    print("Production model was not modified.")
    print("No model was promoted.")


if __name__ == "__main__":
    main()
