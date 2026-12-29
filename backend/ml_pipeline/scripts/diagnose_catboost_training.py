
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
    log_loss,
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

ORIGINAL_PATH = os.path.join(
    MODEL_DIR,
    "binary_5d_CatBoost_regime_candidate.joblib"
)

EXPANDED_PATH = os.path.join(
    EXPERIMENT_DIR,
    "stage2_market_features_candidate.joblib"
)

SEED = 42
PURGE_DAYS = 5
MAX_ITERATIONS = 800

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


def convert_target(series):

    mapping = {
        "Downward": 0,
        "Upward": 1,
        0: 0,
        1: 1,
    }

    result = series.map(mapping)

    if result.isna().any():
        raise ValueError("Unknown target labels.")

    return result.astype(int)


def add_features(df, low, high):

    df = df.copy()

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

    return (
        df[features]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )


def evaluate(model, X, y):

    predictions = (
        model.predict(X).reshape(-1).astype(int)
    )

    probabilities = model.predict_proba(X)[:, 1]

    return {
        "Accuracy": accuracy_score(y, predictions),
        "Balanced_Accuracy": balanced_accuracy_score(
            y, predictions
        ),
        "Macro_F1": f1_score(
            y,
            predictions,
            average="macro",
            zero_division=0
        ),
        "ROC_AUC": roc_auc_score(
            y, probabilities
        ),
        "Log_Loss": log_loss(
            y,
            model.predict_proba(X),
            labels=[0, 1]
        ),
        "Mean_Probability_Up": probabilities.mean(),
        "Std_Probability_Up": probabilities.std(),
        "Predicted_Up_Percentage": (
            predictions == 1
        ).mean(),
    }


def main():

    print("=" * 75)
    print("CATBOOST TRAINING DIAGNOSTICS")
    print("=" * 75)

    original_package = joblib.load(ORIGINAL_PATH)
    expanded_package = joblib.load(EXPANDED_PATH)

    feature_sets = {
        "Original_35": original_package["features"],
        "Expanded_45": expanded_package["features"],
    }

    params = expanded_package["model"].get_params()

    params["iterations"] = MAX_ITERATIONS
    params["random_seed"] = SEED
    params["verbose"] = False
    params["allow_writing_files"] = False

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
    data["Target"] = convert_target(data["Target"])

    data = data.dropna(
        subset=["Date", "Historical_Volatility"]
    )

    data = data.sort_values(
        "Date"
    ).reset_index(drop=True)

    fold_results = []
    learning_results = []
    probability_results = []

    for fold_no, (
        train_end,
        val_start,
        val_end,
    ) in enumerate(FOLDS, start=1):

        print("\n" + "=" * 75)
        print(f"FOLD {fold_no}")
        print("=" * 75)

        train_end = pd.Timestamp(train_end)
        val_start = pd.Timestamp(val_start)
        val_end = pd.Timestamp(val_end)

        fold_train = data[
            data["Date"] <= train_end
        ].copy()

        purge_start = (
            val_start - pd.Timedelta(days=PURGE_DAYS)
        )

        fold_train = fold_train[
            fold_train["Date"] < purge_start
        ]

        fold_val = data[
            (data["Date"] >= val_start)
            & (data["Date"] <= val_end)
        ].copy()

        low = fold_train[
            "Historical_Volatility"
        ].quantile(0.33)

        high = fold_train[
            "Historical_Volatility"
        ].quantile(0.67)

        fold_train = add_features(
            fold_train, low, high
        )

        fold_val = add_features(
            fold_val, low, high
        )

        y_train = fold_train["Target"]
        y_val = fold_val["Target"]

        print("\nTraining class distribution:")
        print(y_train.value_counts(normalize=True))

        print("\nValidation class distribution:")
        print(y_val.value_counts(normalize=True))

        for name, features in feature_sets.items():

            print("\n" + "-" * 60)
            print("Model:", name)
            print("-" * 60)

            X_train = clean_features(
                fold_train, features
            )

            X_val = clean_features(
                fold_val, features
            )

            model = CatBoostClassifier(**params)

            model.fit(
                X_train,
                y_train,
                eval_set=(X_val, y_val),
                early_stopping_rounds=100,
                verbose=False
            )

            best_iteration = model.get_best_iteration()

            evals = model.get_evals_result()

            train_loss = evals["learn"]["Logloss"]
            val_loss = evals["validation"]["Logloss"]

            print("Best iteration:", best_iteration)
            print("Training loss:", train_loss[-1])
            print("Validation loss:", val_loss[-1])

            print(
                "Minimum validation loss:",
                min(val_loss)
            )

            metrics = evaluate(
                model, X_val, y_val
            )

            print("\nValidation metrics:")
            print(metrics)

            fold_results.append({
                "Fold": fold_no,
                "Model": name,
                "Best_Iteration": best_iteration,
                "Training_Loss_Final": train_loss[-1],
                "Validation_Loss_Final": val_loss[-1],
                "Minimum_Validation_Loss": min(val_loss),
                **metrics
            })

            # Learning curve checkpoints.
            checkpoints = [
                1, 2, 5, 10, 20, 50, 100,
                200, 400, 800
            ]

            for iteration in checkpoints:

                if iteration > len(train_loss):
                    continue

                learning_results.append({
                    "Fold": fold_no,
                    "Model": name,
                    "Iteration": iteration,
                    "Training_Logloss": train_loss[
                        iteration - 1
                    ],
                    "Validation_Logloss": val_loss[
                        iteration - 1
                    ],
                })

            probabilities = model.predict_proba(
                X_val
            )[:, 1]

            probability_results.append({
                "Fold": fold_no,
                "Model": name,
                "Probability_Min": probabilities.min(),
                "Probability_Max": probabilities.max(),
                "Probability_Mean": probabilities.mean(),
                "Probability_Std": probabilities.std(),
                "Probability_Median": np.median(
                    probabilities
                ),
                "Predicted_Up_Percentage": (
                    probabilities >= 0.5
                ).mean(),
            })

    fold_df = pd.DataFrame(fold_results)

    learning_df = pd.DataFrame(learning_results)

    probability_df = pd.DataFrame(
        probability_results
    )

    fold_path = os.path.join(
        REPORT_DIR,
        "catboost_training_diagnostics.csv"
    )

    learning_path = os.path.join(
        REPORT_DIR,
        "catboost_learning_curves.csv"
    )

    probability_path = os.path.join(
        REPORT_DIR,
        "catboost_probability_diagnostics.csv"
    )

    fold_df.to_csv(fold_path, index=False)
    learning_df.to_csv(learning_path, index=False)
    probability_df.to_csv(probability_path, index=False)

    print("\n" + "=" * 75)
    print("FINAL TRAINING DIAGNOSTICS")
    print("=" * 75)

    print(
        fold_df.round(4).to_string(index=False)
    )

    print("\nProbability diagnostics:")

    print(
        probability_df.round(4).to_string(
            index=False
        )
    )

    print("\nReports saved:")
    print(fold_path)
    print(learning_path)
    print(probability_path)

    print("\nDiagnostics completed.")
    print("Production model unchanged.")
    print("Test dataset not used.")


if __name__ == "__main__":
    main()
