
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
    BASE_DIR, "ml_pipeline/data/processed/binary_direction_experiment"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "ml_pipeline/models/binary_direction_candidates",
    "binary_5d_CatBoost_regime_candidate.joblib",
)

REPORT_DIR = os.path.join(
    BASE_DIR, "ml_pipeline/data/reports"
)

os.makedirs(REPORT_DIR, exist_ok=True)


def convert_labels(series):
    mapping = {
        "Downward": 0,
        "Upward": 1,
        0: 0,
        1: 1,
    }
    return series.map(mapping).astype(int)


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


def calculate_metrics(y_true, predictions, probabilities):
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "Macro_F1": f1_score(
            y_true, predictions, average="macro"
        ),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
    }


def main():
    print("Loading 5-day training and validation datasets...")

    train_df = pd.read_csv(
        os.path.join(DATA_DIR, "train_5d.csv")
    )

    validation_df = pd.read_csv(
        os.path.join(DATA_DIR, "validation_5d.csv")
    )

    package = joblib.load(MODEL_PATH)
    features = package["features"]

    # Use only training and validation history.
    # The separate test dataset is not loaded.
    data = pd.concat(
        [train_df, validation_df],
        ignore_index=True,
    )

    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values(
        ["Date", "Symbol"]
    ).reset_index(drop=True)

    unique_dates = np.array(
        sorted(data["Date"].unique())
    )

    print("Total observations:", len(data))
    print("Unique dates:", len(unique_dates))
    print("Date range:", unique_dates[0], "to", unique_dates[-1])

    # Three expanding-window folds.
    # Each validation window is chronological.
    folds = [
        (0.50, 0.65),
        (0.65, 0.80),
        (0.80, 0.95),
    ]

    results = []

    original_params = package["model"].get_params()

    # Use the original candidate's training configuration.
    iterations = original_params.get("iterations", 800)
    depth = original_params.get("depth", 6)
    learning_rate = original_params.get("learning_rate", 0.03)
    l2_leaf_reg = original_params.get("l2_leaf_reg", 3)

    for fold_number, (train_end_ratio, val_end_ratio) in enumerate(
        folds, start=1
    ):
        print("\n" + "=" * 65)
        print(f"WALK-FORWARD FOLD {fold_number}")
        print("=" * 65)

        train_end_index = int(
            len(unique_dates) * train_end_ratio
        )

        val_end_index = int(
            len(unique_dates) * val_end_ratio
        )

        # Purge five trading dates between training and validation
        # to reduce overlap from the 5-day forward target.
        validation_start_index = train_end_index + 5

        if validation_start_index >= val_end_index:
            print("Insufficient dates for this fold. Skipping.")
            continue

        train_dates = unique_dates[:train_end_index]

        validation_dates = unique_dates[
            validation_start_index:val_end_index
        ]

        fold_train = data[
            data["Date"].isin(train_dates)
        ].copy()

        fold_val = data[
            data["Date"].isin(validation_dates)
        ].copy()

        print(
            "Training dates:",
            fold_train["Date"].min(),
            "to",
            fold_train["Date"].max(),
        )

        print(
            "Validation dates:",
            fold_val["Date"].min(),
            "to",
            fold_val["Date"].max(),
        )

        print("Training rows:", len(fold_train))
        print("Validation rows:", len(fold_val))

        y_train = convert_labels(fold_train["Target"])
        y_val = convert_labels(fold_val["Target"])

        # Calculate volatility cutoffs using this fold's
        # training data only.
        low_cutoff = fold_train[
            "Historical_Volatility"
        ].quantile(0.25)

        high_cutoff = fold_train[
            "Historical_Volatility"
        ].quantile(0.75)

        fold_train = add_regime_features(
            fold_train, low_cutoff, high_cutoff
        )

        fold_val = add_regime_features(
            fold_val, low_cutoff, high_cutoff
        )

        X_train = fold_train[features].fillna(0)
        X_val = fold_val[features].fillna(0)

        model = CatBoostClassifier(
            iterations=iterations,
            depth=depth,
            learning_rate=learning_rate,
            l2_leaf_reg=l2_leaf_reg,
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
            y_val, predictions, probabilities
        )

        majority_class = int(y_train.mode()[0])

        baseline_predictions = np.full(
            len(y_val), majority_class
        )

        baseline_metrics = calculate_metrics(
            y_val,
            baseline_predictions,
            np.full(len(y_val), float(majority_class)),
        )

        print("\nModel metrics:")
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

        print("\nTraining-majority baseline:")
        for name, value in baseline_metrics.items():
            print(f"{name}: {value:.4f}")

        print("Best iteration:", model.get_best_iteration())

        results.append({
            "Fold": fold_number,
            "Train_Start": str(fold_train["Date"].min().date()),
            "Train_End": str(fold_train["Date"].max().date()),
            "Validation_Start": str(fold_val["Date"].min().date()),
            "Validation_End": str(fold_val["Date"].max().date()),
            "Training_Rows": len(fold_train),
            "Validation_Rows": len(fold_val),
            "Model_Accuracy": metrics["Accuracy"],
            "Baseline_Accuracy": baseline_metrics["Accuracy"],
            "Model_Balanced_Accuracy": metrics["Balanced_Accuracy"],
            "Baseline_Balanced_Accuracy": baseline_metrics["Balanced_Accuracy"],
            "Model_Macro_F1": metrics["Macro_F1"],
            "Baseline_Macro_F1": baseline_metrics["Macro_F1"],
            "Model_ROC_AUC": metrics["ROC_AUC"],
            "Best_Iteration": model.get_best_iteration(),
        })

    if not results:
        print("No folds were evaluated.")
        return

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 65)
    print("WALK-FORWARD RESULTS")
    print("=" * 65)

    print(results_df.to_string(index=False))

    output_path = os.path.join(
        REPORT_DIR,
        "stage2_walk_forward_5d_results.csv",
    )

    results_df.to_csv(output_path, index=False)

    print("\nAverage model metrics:")
    print(
        results_df[
            [
                "Model_Accuracy",
                "Model_Balanced_Accuracy",
                "Model_Macro_F1",
                "Model_ROC_AUC",
            ]
        ].mean().round(4)
    )

    print("\nResults saved to:")
    print(output_path)

    print("\nWalk-forward experiment completed.")
    print("No production model was changed.")


if __name__ == "__main__":
    main()
