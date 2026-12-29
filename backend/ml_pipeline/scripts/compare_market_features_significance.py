
import os
import joblib
import numpy as np
import pandas as pd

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

ORIGINAL_PATH = os.path.join(
    MODEL_DIR,
    "binary_5d_CatBoost_regime_candidate.joblib"
)

EXPANDED_PATH = os.path.join(
    MODEL_DIR,
    "hyperparameter_experiments",
    "stage2_market_features_candidate.joblib"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "ml_pipeline/data/reports"
)

os.makedirs(REPORT_DIR, exist_ok=True)

N_BOOTSTRAPS = 2000
RANDOM_SEED = 42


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

    return labels.astype(int).to_numpy()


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


def calculate_metrics(y, predictions, probabilities):
    return {
        "Accuracy": accuracy_score(y, predictions),
        "Balanced_Accuracy": balanced_accuracy_score(
            y, predictions
        ),
        "Macro_F1": f1_score(
            y, predictions, average="macro"
        ),
        "ROC_AUC": roc_auc_score(
            y, probabilities
        ),
    }


def paired_cluster_bootstrap(
    df,
    y,
    original_predictions,
    original_probabilities,
    expanded_predictions,
    expanded_probabilities,
):
    print("\nStarting paired date-cluster bootstrap...")
    print("Bootstrap iterations:", N_BOOTSTRAPS)

    rng = np.random.default_rng(RANDOM_SEED)

    dates = pd.to_datetime(df["Date"]).to_numpy()

    unique_dates = np.unique(dates)

    date_indices = {
        date: np.flatnonzero(dates == date)
        for date in unique_dates
    }

    baseline_metrics = calculate_metrics(
        y,
        original_predictions,
        original_probabilities,
    )

    candidate_metrics = calculate_metrics(
        y,
        expanded_predictions,
        expanded_probabilities,
    )

    print("\nObserved model differences:")
    observed = {}

    for metric in baseline_metrics:
        difference = (
            candidate_metrics[metric]
            - baseline_metrics[metric]
        )

        observed[metric] = difference

        print(
            f"{metric}: {difference:+.6f}"
        )

    bootstrap_differences = {
        metric: []
        for metric in baseline_metrics
    }

    valid_auc_samples = 0

    for iteration in range(N_BOOTSTRAPS):

        sampled_dates = rng.choice(
            unique_dates,
            size=len(unique_dates),
            replace=True,
        )

        sampled_indices = np.concatenate([
            date_indices[date]
            for date in sampled_dates
        ])

        y_sample = y[sampled_indices]

        original_pred_sample = (
            original_predictions[sampled_indices]
        )

        expanded_pred_sample = (
            expanded_predictions[sampled_indices]
        )

        original_prob_sample = (
            original_probabilities[sampled_indices]
        )

        expanded_prob_sample = (
            expanded_probabilities[sampled_indices]
        )

        original_acc = accuracy_score(
            y_sample,
            original_pred_sample,
        )

        expanded_acc = accuracy_score(
            y_sample,
            expanded_pred_sample,
        )

        original_balanced = balanced_accuracy_score(
            y_sample,
            original_pred_sample,
        )

        expanded_balanced = balanced_accuracy_score(
            y_sample,
            expanded_pred_sample,
        )

        original_f1 = f1_score(
            y_sample,
            original_pred_sample,
            average="macro",
            zero_division=0,
        )

        expanded_f1 = f1_score(
            y_sample,
            expanded_pred_sample,
            average="macro",
            zero_division=0,
        )

        bootstrap_differences["Accuracy"].append(
            expanded_acc - original_acc
        )

        bootstrap_differences[
            "Balanced_Accuracy"
        ].append(
            expanded_balanced - original_balanced
        )

        bootstrap_differences["Macro_F1"].append(
            expanded_f1 - original_f1
        )

        # AUC requires both classes in the sampled data.
        if len(np.unique(y_sample)) == 2:

            original_auc = roc_auc_score(
                y_sample,
                original_prob_sample,
            )

            expanded_auc = roc_auc_score(
                y_sample,
                expanded_prob_sample,
            )

            bootstrap_differences["ROC_AUC"].append(
                expanded_auc - original_auc
            )

            valid_auc_samples += 1

        if (iteration + 1) % 500 == 0:
            print(
                f"Completed {iteration + 1}/"
                f"{N_BOOTSTRAPS}"
            )

    rows = []

    print("\n" + "=" * 70)
    print("DATE-CLUSTER BOOTSTRAP RESULTS")
    print("=" * 70)

    for metric, differences in bootstrap_differences.items():

        values = np.asarray(differences)

        lower = np.percentile(values, 2.5)
        upper = np.percentile(values, 97.5)

        positive_probability = np.mean(values > 0)

        result = {
            "Metric": metric,
            "Observed_Improvement": observed[metric],
            "CI_Lower_95": lower,
            "CI_Upper_95": upper,
            "Bootstrap_Probability_Positive": (
                positive_probability
            ),
            "Bootstrap_Samples": len(values),
        }

        rows.append(result)

        print(f"\nMetric: {metric}")
        print(
            f"Observed improvement: "
            f"{observed[metric]:+.6f}"
        )
        print(
            f"95% CI: [{lower:+.6f}, {upper:+.6f}]"
        )
        print(
            f"Probability of positive difference: "
            f"{positive_probability:.4f}"
        )

        if lower > 0:
            print("Bootstrap interval is entirely positive.")
        elif upper < 0:
            print("Bootstrap interval is entirely negative.")
        else:
            print("Bootstrap interval includes zero.")

    print(
        "\nValid ROC-AUC bootstrap samples:",
        valid_auc_samples,
    )

    return pd.DataFrame(rows)


def main():

    print("Loading untouched test data...")

    test_path = os.path.join(
        DATA_DIR,
        "test_5d.csv",
    )

    test_df = pd.read_csv(test_path)

    test_df["Date"] = pd.to_datetime(
        test_df["Date"]
    )

    original_package = joblib.load(
        ORIGINAL_PATH
    )

    expanded_package = joblib.load(
        EXPANDED_PATH
    )

    low_cutoff = expanded_package[
        "low_volatility_cutoff"
    ]

    high_cutoff = expanded_package[
        "high_volatility_cutoff"
    ]

    test_df = add_regime_features(
        test_df,
        low_cutoff,
        high_cutoff,
    )

    test_df = add_market_features(test_df)

    y = convert_labels(test_df["Target"])

    original_features = original_package["features"]
    expanded_features = expanded_package["features"]

    X_original = (
        test_df[original_features].fillna(0)
    )

    X_expanded = (
        test_df[expanded_features].fillna(0)
    )

    original_model = original_package["model"]
    expanded_model = expanded_package["model"]

    original_predictions = np.asarray(
        original_model.predict(X_original)
    ).reshape(-1).astype(int)

    original_probabilities = (
        original_model.predict_proba(X_original)[:, 1]
    )

    expanded_predictions = np.asarray(
        expanded_model.predict(X_expanded)
    ).reshape(-1).astype(int)

    expanded_probabilities = (
        expanded_model.predict_proba(X_expanded)[:, 1]
    )

    print("Test observations:", len(test_df))
    print("Unique trading dates:", test_df["Date"].nunique())

    # Overall observed metrics
    original_metrics = calculate_metrics(
        y,
        original_predictions,
        original_probabilities,
    )

    expanded_metrics = calculate_metrics(
        y,
        expanded_predictions,
        expanded_probabilities,
    )

    print("\nOriginal model:")
    for name, value in original_metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nExpanded model:")
    for name, value in expanded_metrics.items():
        print(f"{name}: {value:.4f}")

    # Paired date-cluster bootstrap
    results = paired_cluster_bootstrap(
        test_df,
        y,
        original_predictions,
        original_probabilities,
        expanded_predictions,
        expanded_probabilities,
    )

    output_path = os.path.join(
        REPORT_DIR,
        "stage2_market_features_significance.csv",
    )

    results.to_csv(
        output_path,
        index=False,
    )

    print("\nBootstrap report saved:")
    print(output_path)

    print("\nStatistical comparison completed.")
    print("No model was modified or promoted.")


if __name__ == "__main__":
    main()
