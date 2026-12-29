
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
        df["Return_5D"] * df["NIFTY_Return_5D"]
    )

    df["STOCK_VOLATILITY_INTERACTION"] = (
        df["Return_5D"]
        * df["Historical_Volatility"]
    )

    return df


def calculate_metrics(y_true, predictions, probabilities):
    return {
        "Accuracy": accuracy_score(
            y_true, predictions
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "Macro_F1": f1_score(
            y_true,
            predictions,
            average="macro",
            zero_division=0,
        ),
        "ROC_AUC": roc_auc_score(
            y_true, probabilities
        ),
    }


def train_and_evaluate(
    model_name,
    train_df,
    val_df,
    features,
    params,
):
    X_train = train_df[features].fillna(0)
    X_val = val_df[features].fillna(0)

    y_train = convert_labels(train_df["Target"])
    y_val = convert_labels(val_df["Target"])

    model = CatBoostClassifier(
        iterations=params.get("iterations", 800),
        depth=params.get("depth", 6),
        learning_rate=params.get("learning_rate", 0.03),
        l2_leaf_reg=params.get("l2_leaf_reg", 3),
        loss_function="Logloss",
        eval_metric="AUC",
        auto_class_weights="Balanced",
        random_seed=42,
        verbose=False,
        early_stopping_rounds=100,
        allow_writing_files=False,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        use_best_model=True,
    )

    predictions = np.asarray(
        model.predict(X_val)
    ).reshape(-1).astype(int)

    probabilities = model.predict_proba(X_val)[:, 1]

    metrics = calculate_metrics(
        y_val,
        predictions,
        probabilities,
    )

    print(f"\n{model_name}")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    print("Best iteration:", model.get_best_iteration())

    return metrics, model.get_best_iteration()


def main():
    print("Loading training and validation datasets...")

    train_df = pd.read_csv(
        os.path.join(DATA_DIR, "train_5d.csv")
    )

    validation_df = pd.read_csv(
        os.path.join(DATA_DIR, "validation_5d.csv")
    )

    # Test data is deliberately not loaded.
    data = pd.concat(
        [train_df, validation_df],
        ignore_index=True,
    )

    data["Date"] = pd.to_datetime(data["Date"])

    data = data.sort_values(
        ["Date", "Symbol"]
    ).reset_index(drop=True)

    package = joblib.load(MODEL_PATH)

    original_features = package["features"]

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

    params = package["model"].get_params()

    unique_dates = np.array(
        sorted(data["Date"].unique())
    )

    print("Total observations:", len(data))
    print("Unique dates:", len(unique_dates))
    print(
        "Date range:",
        unique_dates[0],
        "to",
        unique_dates[-1],
    )

    # Expanding-window validation.
    # Five trading dates are purged before each validation block.
    folds = [
        (0.50, 0.65),
        (0.65, 0.80),
        (0.80, 0.95),
    ]

    results = []

    for fold_number, (
        train_end_ratio,
        validation_end_ratio,
    ) in enumerate(folds, start=1):

        print("\n" + "=" * 70)
        print(f"WALK-FORWARD FOLD {fold_number}")
        print("=" * 70)

        train_end_index = int(
            len(unique_dates) * train_end_ratio
        )

        validation_end_index = int(
            len(unique_dates) * validation_end_ratio
        )

        validation_start_index = train_end_index + 5

        if validation_start_index >= validation_end_index:
            print("Insufficient dates. Skipping fold.")
            continue

        train_dates = unique_dates[:train_end_index]

        validation_dates = unique_dates[
            validation_start_index:validation_end_index
        ]

        fold_train = data[
            data["Date"].isin(train_dates)
        ].copy()

        fold_val = data[
            data["Date"].isin(validation_dates)
        ].copy()

        print(
            "Training period:",
            fold_train["Date"].min().date(),
            "to",
            fold_train["Date"].max().date(),
        )

        print(
            "Validation period:",
            fold_val["Date"].min().date(),
            "to",
            fold_val["Date"].max().date(),
        )

        print("Training rows:", len(fold_train))
        print("Validation rows:", len(fold_val))

        # Calculate thresholds using fold training data only.
        low_cutoff = fold_train[
            "Historical_Volatility"
        ].quantile(0.25)

        high_cutoff = fold_train[
            "Historical_Volatility"
        ].quantile(0.75)

        fold_train = add_regime_features(
            fold_train,
            low_cutoff,
            high_cutoff,
        )

        fold_val = add_regime_features(
            fold_val,
            low_cutoff,
            high_cutoff,
        )

        fold_train = add_market_features(fold_train)
        fold_val = add_market_features(fold_val)

        print("\nTraining original feature model...")

        original_metrics, original_iteration = (
            train_and_evaluate(
                "ORIGINAL 35-FEATURE MODEL",
                fold_train,
                fold_val,
                original_features,
                params,
            )
        )

        print("\nTraining expanded feature model...")

        expanded_metrics, expanded_iteration = (
            train_and_evaluate(
                "EXPANDED 45-FEATURE MODEL",
                fold_train,
                fold_val,
                expanded_features,
                params,
            )
        )

        result = {
            "Fold": fold_number,
            "Train_Start": str(
                fold_train["Date"].min().date()
            ),
            "Train_End": str(
                fold_train["Date"].max().date()
            ),
            "Validation_Start": str(
                fold_val["Date"].min().date()
            ),
            "Validation_End": str(
                fold_val["Date"].max().date()
            ),
            "Training_Rows": len(fold_train),
            "Validation_Rows": len(fold_val),
        }

        for metric in original_metrics:
            result[f"Original_{metric}"] = (
                original_metrics[metric]
            )

            result[f"Expanded_{metric}"] = (
                expanded_metrics[metric]
            )

            result[f"Improvement_{metric}"] = (
                expanded_metrics[metric]
                - original_metrics[metric]
            )

        result["Original_Best_Iteration"] = (
            original_iteration
        )

        result["Expanded_Best_Iteration"] = (
            expanded_iteration
        )

        results.append(result)

    if not results:
        print("No folds were evaluated.")
        return

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("WALK-FORWARD MODEL COMPARISON")
    print("=" * 70)

    print(results_df.to_string(index=False))

    metric_names = [
        "Accuracy",
        "Balanced_Accuracy",
        "Macro_F1",
        "ROC_AUC",
    ]

    print("\nAverage performance across folds:")

    for metric in metric_names:
        original_mean = results_df[
            f"Original_{metric}"
        ].mean()

        expanded_mean = results_df[
            f"Expanded_{metric}"
        ].mean()

        improvement_mean = results_df[
            f"Improvement_{metric}"
        ].mean()

        print(f"\n{metric}")
        print(f"Original:  {original_mean:.4f}")
        print(f"Expanded:  {expanded_mean:.4f}")
        print(f"Difference: {improvement_mean:+.4f}")

    output_path = os.path.join(
        REPORT_DIR,
        "stage2_market_features_walk_forward.csv",
    )

    results_df.to_csv(
        output_path,
        index=False,
    )

    print("\nReport saved:")
    print(output_path)

    print("\nWalk-forward comparison completed.")
    print("No production model was modified.")
    print("Test dataset was not used.")


if __name__ == "__main__":
    main()
