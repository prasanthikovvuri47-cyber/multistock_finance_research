
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
)

BASE = Path(__file__).resolve().parents[1]

DATA_DIR = (
    BASE / "data" / "processed" /
    "market_relative_experiment"
)

MODEL_DIR = BASE / "models" / "market_relative_candidates"

HORIZONS = [5, 10, 20]


def load_artifact(experiment, horizon):

    files = list(
        MODEL_DIR.glob(
            f"{experiment}_{horizon}d_*.joblib"
        )
    )

    if len(files) != 1:
        raise FileNotFoundError(
            f"Expected one model, found {len(files)}"
        )

    import joblib
    return joblib.load(files[0])


def calculate_metrics(y, prediction):

    return {
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(
            y, prediction
        ),
        "macro_f1": f1_score(
            y,
            prediction,
            average="macro",
            zero_division=0,
        ),
    }


def main():

    results = []

    for horizon in HORIZONS:

        print("\n" + "=" * 65)
        print(f"{horizon}-DAY BASELINE EVALUATION")
        print("=" * 65)

        df = pd.read_csv(
            DATA_DIR / f"test_{horizon}d.csv"
        )

        y = df["Target"]

        class_counts = y.value_counts()

        print("\nActual class distribution:")
        print(class_counts)

        print("\nActual class percentages:")
        print(
            (y.value_counts(normalize=True) * 100)
            .round(2)
        )

        # Majority-class baseline.
        majority_class = class_counts.idxmax()

        majority_predictions = np.repeat(
            majority_class,
            len(y),
        )

        majority_metrics = calculate_metrics(
            y,
            majority_predictions,
        )

        print("\nMajority-class baseline:")
        print("Predicted class:", majority_class)
        print(majority_metrics)

        # Uniform random baseline, averaged over trials.
        rng = np.random.default_rng(42)

        classes = sorted(y.unique())
        random_accuracies = []
        random_macro_f1 = []

        for _ in range(100):

            random_predictions = rng.choice(
                classes,
                size=len(y),
            )

            random_metrics = calculate_metrics(
                y,
                random_predictions,
            )

            random_accuracies.append(
                random_metrics["accuracy"]
            )

            random_macro_f1.append(
                random_metrics["macro_f1"]
            )

        print("\nUniform random baseline (100 trials):")
        print(
            "Mean accuracy:",
            round(np.mean(random_accuracies), 4),
        )
        print(
            "Mean macro-F1:",
            round(np.mean(random_macro_f1), 4),
        )

        for experiment in [
            "volatility_only",
            "market_relative",
        ]:

            artifact = load_artifact(
                experiment,
                horizon,
            )

            model = artifact["model"]
            features = artifact["features"]
            model_classes = artifact["classes"]

            predictions_encoded = model.predict(
                df[features].astype(float)
            )

            predictions = np.array([
                model_classes[int(value)]
                for value in predictions_encoded
            ])

            model_metrics = calculate_metrics(
                y,
                predictions,
            )

            prediction_distribution = (
                pd.Series(predictions)
                .value_counts(normalize=True)
                .mul(100)
                .round(2)
            )

            print(f"\n{experiment.upper()} MODEL")
            print(model_metrics)

            print("Prediction distribution (%):")
            print(prediction_distribution)

            results.append({
                "horizon": horizon,
                "experiment": experiment,
                **model_metrics,
                "majority_baseline_accuracy":
                    majority_metrics["accuracy"],
                "majority_baseline_macro_f1":
                    majority_metrics["macro_f1"],
            })

    report = pd.DataFrame(results)

    output = (
        BASE / "data" / "reports" /
        "baseline_comparison.csv"
    )

    report.to_csv(output, index=False)

    print("\nFINAL BASELINE COMPARISON")
    print(report.to_string(index=False))

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
