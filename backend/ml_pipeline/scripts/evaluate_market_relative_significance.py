
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score

BASE = Path(__file__).resolve().parents[1]

DATA_DIR = (
    BASE / "data" / "processed" /
    "market_relative_experiment"
)

MODEL_DIR = BASE / "models" / "market_relative_candidates"

HORIZONS = [5, 10, 20]

BOOTSTRAP_ITERATIONS = 2000
RANDOM_STATE = 42


def load_model(experiment, horizon):

    matches = list(
        MODEL_DIR.glob(
            f"{experiment}_{horizon}d_*.joblib"
        )
    )

    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one model for {experiment}, "
            f"{horizon}d; found {matches}"
        )

    return joblib.load(matches[0])


def calculate_metrics(y, predictions):

    return {
        "accuracy": accuracy_score(y, predictions),
        "macro_f1": f1_score(
            y,
            predictions,
            average="macro",
            zero_division=0,
        ),
    }


def date_cluster_bootstrap(
    df,
    y,
    pred_base,
    pred_new,
    iterations=2000,
):

    rng = np.random.default_rng(RANDOM_STATE)

    dates = df["Date"].astype(str).to_numpy()
    unique_dates = np.unique(dates)

    date_indices = {
        date: np.flatnonzero(dates == date)
        for date in unique_dates
    }

    accuracy_differences = []
    f1_differences = []

    for _ in range(iterations):

        sampled_dates = rng.choice(
            unique_dates,
            size=len(unique_dates),
            replace=True,
        )

        indices = np.concatenate([
            date_indices[date]
            for date in sampled_dates
        ])

        y_sample = y[indices]
        base_sample = pred_base[indices]
        new_sample = pred_new[indices]

        base_metrics = calculate_metrics(
            y_sample,
            base_sample,
        )

        new_metrics = calculate_metrics(
            y_sample,
            new_sample,
        )

        accuracy_differences.append(
            new_metrics["accuracy"] -
            base_metrics["accuracy"]
        )

        f1_differences.append(
            new_metrics["macro_f1"] -
            base_metrics["macro_f1"]
        )

    return {
        "accuracy_ci": np.percentile(
            accuracy_differences,
            [2.5, 97.5],
        ),
        "macro_f1_ci": np.percentile(
            f1_differences,
            [2.5, 97.5],
        ),
    }


def main():

    print("=" * 70)
    print("MARKET-RELATIVE STATISTICAL SIGNIFICANCE TEST")
    print("=" * 70)

    for horizon in HORIZONS:

        print(f"\n{'=' * 60}")
        print(f"HORIZON: {horizon} DAYS")
        print(f"{'=' * 60}")

        test_df = pd.read_csv(
            DATA_DIR / f"test_{horizon}d.csv"
        )

        y = test_df["Target"].to_numpy()

        base_artifact = load_model(
            "volatility_only",
            horizon,
        )

        new_artifact = load_model(
            "market_relative",
            horizon,
        )

        base_features = base_artifact["features"]
        new_features = new_artifact["features"]

        base_model = base_artifact["model"]
        new_model = new_artifact["model"]

        base_classes = base_artifact["classes"]
        new_classes = new_artifact["classes"]

        if base_classes != new_classes:
            raise ValueError(
                "Model class mappings are different."
            )

        X_base = test_df[base_features].astype(float)
        X_new = test_df[new_features].astype(float)

        pred_base_encoded = base_model.predict(X_base)
        pred_new_encoded = new_model.predict(X_new)

        pred_base = np.array([
            base_classes[int(value)]
            for value in pred_base_encoded
        ])

        pred_new = np.array([
            new_classes[int(value)]
            for value in pred_new_encoded
        ])

        base_metrics = calculate_metrics(y, pred_base)
        new_metrics = calculate_metrics(y, pred_new)

        print("\nObserved test performance")

        print(
            "Volatility-only accuracy:",
            round(base_metrics["accuracy"], 5),
        )

        print(
            "Market-relative accuracy:",
            round(new_metrics["accuracy"], 5),
        )

        print(
            "Accuracy improvement:",
            round(
                new_metrics["accuracy"] -
                base_metrics["accuracy"],
                5,
            ),
        )

        print(
            "Volatility-only macro-F1:",
            round(base_metrics["macro_f1"], 5),
        )

        print(
            "Market-relative macro-F1:",
            round(new_metrics["macro_f1"], 5),
        )

        print(
            "Macro-F1 improvement:",
            round(
                new_metrics["macro_f1"] -
                base_metrics["macro_f1"],
                5,
            ),
        )

        # McNemar-style paired accuracy test.
        base_correct = pred_base == y
        new_correct = pred_new == y

        base_only_correct = int(
            np.sum(base_correct & ~new_correct)
        )

        new_only_correct = int(
            np.sum(~base_correct & new_correct)
        )

        discordant = (
            base_only_correct + new_only_correct
        )

        if discordant:
            p_value = binomtest(
                new_only_correct,
                discordant,
                p=0.5,
                alternative="two-sided",
            ).pvalue
        else:
            p_value = 1.0

        print("\nPaired accuracy test")

        print("Base-only correct:", base_only_correct)
        print("New-only correct:", new_only_correct)
        print("McNemar exact p-value:", round(p_value, 6))

        # Bootstrap by date to account for cross-sectional
        # dependence between stocks on the same trading date.
        bootstrap = date_cluster_bootstrap(
            test_df,
            y,
            pred_base,
            pred_new,
            BOOTSTRAP_ITERATIONS,
        )

        accuracy_ci = bootstrap["accuracy_ci"]
        f1_ci = bootstrap["macro_f1_ci"]

        print("\nDate-cluster bootstrap 95% confidence intervals")

        print(
            "Accuracy difference:",
            f"[{accuracy_ci[0]:.5f}, "
            f"{accuracy_ci[1]:.5f}]",
        )

        print(
            "Macro-F1 difference:",
            f"[{f1_ci[0]:.5f}, "
            f"{f1_ci[1]:.5f}]",
        )

        if accuracy_ci[0] > 0:
            print(
                "Accuracy result: positive improvement "
                "in this bootstrap interval."
            )
        elif accuracy_ci[1] < 0:
            print(
                "Accuracy result: market-relative model "
                "performed worse."
            )
        else:
            print(
                "Accuracy result: improvement is "
                "not clearly distinguishable from zero."
            )


if __name__ == "__main__":
    main()
