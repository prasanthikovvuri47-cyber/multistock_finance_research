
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


def calculate_metrics(group):
    y_true = group["Actual"].to_numpy()
    predictions = group["Predicted"].to_numpy()
    probabilities = group["Upward_Probability"].to_numpy()

    if len(np.unique(y_true)) < 2:
        auc = np.nan
    else:
        auc = roc_auc_score(y_true, probabilities)

    return {
        "Samples": len(group),
        "Accuracy": accuracy_score(y_true, predictions),
        "Balanced_Accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "Macro_F1": f1_score(
            y_true, predictions, average="macro",
            zero_division=0
        ),
        "ROC_AUC": auc,
        "Downward_Recall": (
            (predictions[y_true == 0] == 0).mean()
            if np.any(y_true == 0) else np.nan
        ),
        "Upward_Recall": (
            (predictions[y_true == 1] == 1).mean()
            if np.any(y_true == 1) else np.nan
        ),
    }


def analyze_group(df, column, title):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    rows = []

    for regime, group in df.groupby(column):
        metrics = calculate_metrics(group)
        metrics["Regime"] = regime
        rows.append(metrics)

    result = pd.DataFrame(rows)

    columns = [
        "Regime",
        "Samples",
        "Accuracy",
        "Balanced_Accuracy",
        "Macro_F1",
        "ROC_AUC",
        "Downward_Recall",
        "Upward_Recall",
    ]

    result = result[columns]

    print(result.round(4).to_string(index=False))

    return result


def main():
    print("Loading validation dataset...")

    val_path = os.path.join(
        DATA_DIR, "validation_5d.csv"
    )

    val_df = pd.read_csv(val_path)
    val_df["Date"] = pd.to_datetime(val_df["Date"])

    package = joblib.load(MODEL_PATH)

    model = package["model"]
    features = package["features"]

    low_cutoff = package.get(
        "low_volatility_cutoff",
        0.21259098440780533
    )

    high_cutoff = package.get(
        "high_volatility_cutoff",
        0.3000850758107401
    )

    val_df = add_regime_features(
        val_df,
        low_cutoff,
        high_cutoff
    )

    X_val = val_df[features].fillna(0)

    y_true = convert_labels(val_df["Target"])

    predictions = np.asarray(
        model.predict(X_val)
    ).reshape(-1).astype(int)

    probabilities = model.predict_proba(X_val)[:, 1]

    analysis_df = val_df.copy()

    analysis_df["Actual"] = y_true.to_numpy()
    analysis_df["Predicted"] = predictions
    analysis_df["Upward_Probability"] = probabilities

    # Volatility regimes based on original training cutoffs
    analysis_df["Volatility_Regime"] = np.select(
        [
            analysis_df["Historical_Volatility"] <= low_cutoff,
            analysis_df["Historical_Volatility"] >= high_cutoff,
        ],
        [
            "Low Volatility",
            "High Volatility",
        ],
        default="Medium Volatility",
    )

    # Market direction regimes
    analysis_df["NIFTY_Regime"] = np.where(
        analysis_df["NIFTY_Return_5D"] >= 0,
        "Positive NIFTY",
        "Negative NIFTY",
    )

    # Combined market regimes
    analysis_df["Combined_Regime"] = (
        analysis_df["Volatility_Regime"]
        + " | "
        + analysis_df["NIFTY_Regime"]
    )

    # Overall validation metrics
    print("\nOVERALL VALIDATION RESULTS")
    print("-" * 50)

    overall = calculate_metrics(analysis_df)

    for metric, value in overall.items():
        print(f"{metric}: {value:.4f}" if isinstance(value, float)
              else f"{metric}: {value}")

    print("\nConfusion matrix:")
    print(
        confusion_matrix(
            analysis_df["Actual"],
            analysis_df["Predicted"]
        )
    )

    # Individual regime analyses
    volatility_results = analyze_group(
        analysis_df,
        "Volatility_Regime",
        "VOLATILITY REGIME ANALYSIS"
    )

    nifty_results = analyze_group(
        analysis_df,
        "NIFTY_Regime",
        "NIFTY MARKET DIRECTION ANALYSIS"
    )

    combined_results = analyze_group(
        analysis_df,
        "Combined_Regime",
        "COMBINED MARKET REGIME ANALYSIS"
    )

    # Save detailed results
    volatility_results.to_csv(
        os.path.join(
            REPORT_DIR,
            "stage2_volatility_regime_analysis.csv"
        ),
        index=False
    )

    nifty_results.to_csv(
        os.path.join(
            REPORT_DIR,
            "stage2_nifty_regime_analysis.csv"
        ),
        index=False
    )

    combined_results.to_csv(
        os.path.join(
            REPORT_DIR,
            "stage2_combined_regime_analysis.csv"
        ),
        index=False
    )

    print("\nReports saved in:")
    print(REPORT_DIR)

    print("\nMarket regime analysis completed.")
    print("No model was modified.")


if __name__ == "__main__":
    main()
