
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

MODEL_PATH = os.path.join(
    EXPERIMENT_DIR,
    "stage2_market_features_candidate.joblib"
)

SEED = 42
PURGE_DAYS = 5


def convert_target(series):
    mapping = {
        "Downward": 0,
        "Upward": 1,
        0: 0,
        1: 1,
    }

    result = series.map(mapping)

    if result.isna().any():
        raise ValueError("Unknown target labels found.")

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
        raise ValueError(f"Missing features: {missing}")

    return (
        df[features]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )


def calculate_metrics(y, predictions, probabilities):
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
            y,
            probabilities
        ) if len(np.unique(y)) == 2 else np.nan,
    }


def main():

    print("=" * 70)
    print("ABLATION MODEL STABILITY ANALYSIS")
    print("=" * 70)

    package = joblib.load(MODEL_PATH)

    features = package["features"]
    saved_model = package["model"]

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

    data = data.sort_values(
        "Date"
    ).reset_index(drop=True)

    print("Total rows:", len(data))
    print("Features:", len(features))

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

    params = saved_model.get_params()

    params["iterations"] = 800
    params["random_seed"] = SEED
    params["verbose"] = False
    params["allow_writing_files"] = False

    fold_results = []
    stock_results = []
    regime_results = []

    for fold_no, (
        train_end,
        val_start,
        val_end,
    ) in enumerate(folds, start=1):

        print("\n" + "=" * 70)
        print(f"FOLD {fold_no}")
        print("=" * 70)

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

        X_train = clean_features(
            fold_train, features
        )

        X_val = clean_features(
            fold_val, features
        )

        y_train = fold_train["Target"]
        y_val = fold_val["Target"]

        # Train a fresh model for this fold.
        model = CatBoostClassifier(**params)

        model.fit(
            X_train,
            y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=100,
            verbose=False
        )

        pred = model.predict(X_val).reshape(-1).astype(int)

        prob = model.predict_proba(X_val)[:, 1]

        model_metrics = calculate_metrics(
            y_val, pred, prob
        )

        # Majority baseline learned only from training.
        majority_class = int(y_train.mode().iloc[0])

        majority_predictions = np.full(
            len(y_val),
            majority_class
        )

        majority_probabilities = np.full(
            len(y_val),
            y_train.mean()
        )

        majority_metrics = calculate_metrics(
            y_val,
            majority_predictions,
            majority_probabilities
        )

        # Deterministic random baseline.
        rng = np.random.default_rng(
            SEED + fold_no
        )

        random_probabilities = rng.random(
            len(y_val)
        )

        random_predictions = (
            random_probabilities >= 0.5
        ).astype(int)

        random_metrics = calculate_metrics(
            y_val,
            random_predictions,
            random_probabilities
        )

        print("\nModel performance:")
        print(model_metrics)

        print("\nMajority baseline:")
        print(majority_metrics)

        print("\nRandom baseline:")
        print(random_metrics)

        fold_results.append({
            "Fold": fold_no,
            "Model": "Expanded_45",
            **model_metrics
        })

        fold_results.append({
            "Fold": fold_no,
            "Model": "Majority_Baseline",
            **majority_metrics
        })

        fold_results.append({
            "Fold": fold_no,
            "Model": "Random_Baseline",
            **random_metrics
        })

        fold_val = fold_val.copy()

        fold_val["Prediction"] = pred
        fold_val["Probability_Up"] = prob

        # ---------------------------------------------
        # Individual stock performance
        # ---------------------------------------------

        stock_column = next(
            (
                column for column in [
                    "Symbol",
                    "Ticker",
                    "Stock",
                    "symbol"
                ]
                if column in fold_val.columns
            ),
            None
        )

        if stock_column is not None:

            for stock, group in fold_val.groupby(
                stock_column
            ):

                if group["Target"].nunique() < 2:
                    auc = np.nan
                else:
                    auc = roc_auc_score(
                        group["Target"],
                        group["Probability_Up"]
                    )

                stock_results.append({
                    "Fold": fold_no,
                    "Stock": stock,
                    "Rows": len(group),
                    "Accuracy": accuracy_score(
                        group["Target"],
                        group["Prediction"]
                    ),
                    "Macro_F1": f1_score(
                        group["Target"],
                        group["Prediction"],
                        average="macro",
                        zero_division=0
                    ),
                    "ROC_AUC": auc
                })

        else:
            print(
                "No stock identifier column found; "
                "stock-level analysis skipped."
            )

        # ---------------------------------------------
        # Market regime performance
        # ---------------------------------------------

        fold_val["Market_Regime"] = np.where(
            fold_val["NIFTY_Return_5D"] >= 0,
            "Positive_NIFTY",
            "Negative_NIFTY"
        )

        for regime, group in fold_val.groupby(
            "Market_Regime"
        ):

            regime_results.append({
                "Fold": fold_no,
                "Market_Regime": regime,
                "Rows": len(group),
                "Accuracy": accuracy_score(
                    group["Target"],
                    group["Prediction"]
                ),
                "Balanced_Accuracy": (
                    balanced_accuracy_score(
                        group["Target"],
                        group["Prediction"]
                    )
                ),
                "Macro_F1": f1_score(
                    group["Target"],
                    group["Prediction"],
                    average="macro",
                    zero_division=0
                )
            })

    # ---------------------------------------------
    # Save reports
    # ---------------------------------------------

    fold_df = pd.DataFrame(fold_results)

    fold_path = os.path.join(
        REPORT_DIR,
        "ablation_stability_fold_results.csv"
    )

    fold_df.to_csv(fold_path, index=False)

    summary = (
        fold_df.groupby("Model")[
            [
                "Accuracy",
                "Balanced_Accuracy",
                "Macro_F1",
                "ROC_AUC"
            ]
        ].mean().reset_index()
    )

    summary_path = os.path.join(
        REPORT_DIR,
        "ablation_stability_summary.csv"
    )

    summary.to_csv(summary_path, index=False)

    if stock_results:
        stock_df = pd.DataFrame(stock_results)

        stock_path = os.path.join(
            REPORT_DIR,
            "ablation_stock_stability.csv"
        )

        stock_df.to_csv(stock_path, index=False)

        print("\nStock-level results:")
        print(
            stock_df.groupby("Stock")[
                ["Accuracy", "Macro_F1"]
            ].mean().describe().round(4)
        )

        print("Stock report:", stock_path)

    if regime_results:
        regime_df = pd.DataFrame(regime_results)

        regime_path = os.path.join(
            REPORT_DIR,
            "ablation_market_regime_stability.csv"
        )

        regime_df.to_csv(
            regime_path,
            index=False
        )

        print("\nMarket regime results:")
        print(
            regime_df.groupby("Market_Regime")[
                [
                    "Accuracy",
                    "Balanced_Accuracy",
                    "Macro_F1"
                ]
            ].mean().round(4)
        )

        print("Regime report:", regime_path)

    print("\n" + "=" * 70)
    print("FINAL BASELINE COMPARISON")
    print("=" * 70)

    print(summary.round(4).to_string(index=False))

    print("\nReports saved:")
    print(fold_path)
    print(summary_path)

    print("\nStability analysis completed.")
    print("Production model unchanged.")
    print("Test dataset not used.")
    print("No model promoted.")


if __name__ == "__main__":
    main()
