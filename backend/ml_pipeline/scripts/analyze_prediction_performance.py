
import joblib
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

REPORT_DIR = BASE / "data" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = [5, 10, 20]


def load_artifact(experiment, horizon):

    files = list(
        MODEL_DIR.glob(
            f"{experiment}_{horizon}d_*.joblib"
        )
    )

    if len(files) != 1:
        raise FileNotFoundError(
            f"Expected one model for {experiment}, "
            f"horizon {horizon}; found {len(files)}"
        )

    return joblib.load(files[0])


def decode_predictions(model, artifact, df):

    features = artifact["features"]
    classes = artifact["classes"]

    X = df[features].astype(float)

    encoded = model.predict(X)

    return np.array([
        classes[int(value)]
        for value in encoded
    ])


def metrics(y, prediction):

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

    year_results = []
    stock_results = []
    class_results = []

    for horizon in HORIZONS:

        print("\n" + "=" * 70)
        print(f"ANALYSING {horizon}-DAY PREDICTIONS")
        print("=" * 70)

        df = pd.read_csv(
            DATA_DIR / f"test_{horizon}d.csv",
            parse_dates=["Date"],
        )

        base_artifact = load_artifact(
            "volatility_only",
            horizon,
        )

        new_artifact = load_artifact(
            "market_relative",
            horizon,
        )

        base_predictions = decode_predictions(
            base_artifact["model"],
            base_artifact,
            df,
        )

        new_predictions = decode_predictions(
            new_artifact["model"],
            new_artifact,
            df,
        )

        df["Year"] = df["Date"].dt.year

        df["Base_Prediction"] = base_predictions
        df["New_Prediction"] = new_predictions

        df["Base_Correct"] = (
            df["Base_Prediction"] == df["Target"]
        )

        df["New_Correct"] = (
            df["New_Prediction"] == df["Target"]
        )

        # --------------------------------------------------
        # YEAR-WISE PERFORMANCE
        # --------------------------------------------------

        print("\nYEAR-WISE PERFORMANCE")

        for year, group in df.groupby("Year"):

            base = metrics(
                group["Target"],
                group["Base_Prediction"],
            )

            new = metrics(
                group["Target"],
                group["New_Prediction"],
            )

            result = {
                "horizon": horizon,
                "year": int(year),
                "rows": len(group),
                "base_accuracy": base["accuracy"],
                "new_accuracy": new["accuracy"],
                "accuracy_difference":
                    new["accuracy"] - base["accuracy"],
                "base_macro_f1": base["macro_f1"],
                "new_macro_f1": new["macro_f1"],
                "macro_f1_difference":
                    new["macro_f1"] - base["macro_f1"],
            }

            year_results.append(result)

            print(
                f"{year}: "
                f"Base={base['accuracy']:.4f}, "
                f"Market-relative={new['accuracy']:.4f}, "
                f"Difference="
                f"{result['accuracy_difference']:+.4f}"
            )

        # --------------------------------------------------
        # STOCK-WISE PERFORMANCE
        # --------------------------------------------------

        print("\nSTOCK-WISE PERFORMANCE")

        for symbol, group in df.groupby("Symbol"):

            base = metrics(
                group["Target"],
                group["Base_Prediction"],
            )

            new = metrics(
                group["Target"],
                group["New_Prediction"],
            )

            result = {
                "horizon": horizon,
                "symbol": symbol,
                "rows": len(group),
                "base_accuracy": base["accuracy"],
                "new_accuracy": new["accuracy"],
                "accuracy_difference":
                    new["accuracy"] - base["accuracy"],
                "base_macro_f1": base["macro_f1"],
                "new_macro_f1": new["macro_f1"],
            }

            stock_results.append(result)

        stock_df = pd.DataFrame([
            r for r in stock_results
            if r["horizon"] == horizon
        ])

        print("\nTop 10 stocks by market-relative accuracy:")

        print(
            stock_df.sort_values(
                "new_accuracy",
                ascending=False,
            ).head(10).to_string(index=False)
        )

        print("\nBottom 10 stocks by market-relative accuracy:")

        print(
            stock_df.sort_values(
                "new_accuracy",
                ascending=True,
            ).head(10).to_string(index=False)
        )

        # --------------------------------------------------
        # CLASS-WISE PERFORMANCE
        # --------------------------------------------------

        print("\nCLASS-WISE PERFORMANCE")

        report = classification_report(
            df["Target"],
            df["New_Prediction"],
            output_dict=True,
            zero_division=0,
        )

        for class_name in [
            "Downward",
            "Sideways",
            "Upward",
        ]:

            if class_name not in report:
                continue

            result = {
                "horizon": horizon,
                "class": class_name,
                "precision": report[class_name]["precision"],
                "recall": report[class_name]["recall"],
                "f1": report[class_name]["f1-score"],
                "support": report[class_name]["support"],
            }

            class_results.append(result)

            print(
                f"{class_name}: "
                f"Precision={result['precision']:.4f}, "
                f"Recall={result['recall']:.4f}, "
                f"F1={result['f1']:.4f}"
            )

    # ------------------------------------------------------
    # SAVE REPORTS
    # ------------------------------------------------------

    year_df = pd.DataFrame(year_results)
    stock_df = pd.DataFrame(stock_results)
    class_df = pd.DataFrame(class_results)

    year_df.to_csv(
        REPORT_DIR / "year_wise_performance.csv",
        index=False,
    )

    stock_df.to_csv(
        REPORT_DIR / "stock_wise_performance.csv",
        index=False,
    )

    class_df.to_csv(
        REPORT_DIR / "class_wise_performance.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("PERFORMANCE ANALYSIS COMPLETED")
    print("=" * 70)

    print("Reports saved in:", REPORT_DIR)


if __name__ == "__main__":
    main()
