
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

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
    "hyperparameter_experiments",
    "stage2_market_features_candidate.joblib"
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


def main():

    print("Loading training and validation datasets...")

    train_df = pd.read_csv(
        os.path.join(DATA_DIR, "train_5d.csv")
    )

    val_df = pd.read_csv(
        os.path.join(DATA_DIR, "validation_5d.csv")
    )

    package = joblib.load(MODEL_PATH)

    model = package["model"]
    features = package["features"]

    low_cutoff = package["low_volatility_cutoff"]
    high_cutoff = package["high_volatility_cutoff"]

    # Calculate correlation using training data only.
    train_df = add_regime_features(
        train_df,
        low_cutoff,
        high_cutoff
    )

    train_df = add_market_features(train_df)

    # Prepare validation features for permutation importance.
    val_df = add_regime_features(
        val_df,
        low_cutoff,
        high_cutoff
    )

    val_df = add_market_features(val_df)

    X_train = train_df[features].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    X_val = val_df[features].replace(
        [np.inf, -np.inf], np.nan
    ).fillna(0)

    y_val = convert_labels(val_df["Target"])

    print("Total features:", len(features))

    # -------------------------------------------------
    # 1. CatBoost built-in feature importance
    # -------------------------------------------------

    print("\n" + "=" * 65)
    print("CATBOOST FEATURE IMPORTANCE")
    print("=" * 65)

    importance_values = model.get_feature_importance()

    importance_df = pd.DataFrame({
        "Feature": features,
        "Importance": importance_values,
    })

    importance_df = importance_df.sort_values(
        "Importance",
        ascending=False
    ).reset_index(drop=True)

    importance_df["Importance_Percent"] = (
        importance_df["Importance"]
        / importance_df["Importance"].sum()
        * 100
    )

    print(
        importance_df.head(25).round(4).to_string(
            index=False
        )
    )

    importance_path = os.path.join(
        REPORT_DIR,
        "stage2_market_feature_importance.csv"
    )

    importance_df.to_csv(
        importance_path,
        index=False
    )

    # -------------------------------------------------
    # 2. Group importance
    # -------------------------------------------------

    original_package = joblib.load(
        os.path.join(
            MODEL_DIR,
            "binary_5d_CatBoost_regime_candidate.joblib"
        )
    )

    original_features = original_package["features"]

    importance_df["Feature_Group"] = (
        importance_df["Feature"].apply(
            lambda feature:
            "Original Features"
            if feature in original_features
            else "Additional Market Features"
        )
    )

    group_importance = (
        importance_df.groupby("Feature_Group")[
            "Importance_Percent"
        ].sum().reset_index()
    )

    print("\nFeature group importance:")
    print(group_importance.to_string(index=False))

    group_path = os.path.join(
        REPORT_DIR,
        "stage2_market_feature_group_importance.csv"
    )

    group_importance.to_csv(
        group_path,
        index=False
    )

    # -------------------------------------------------
    # 3. Correlation analysis
    # -------------------------------------------------

    print("\n" + "=" * 65)
    print("FEATURE CORRELATION ANALYSIS")
    print("=" * 65)

    correlation = X_train.corr().abs()

    upper_triangle = correlation.where(
        np.triu(
            np.ones(correlation.shape),
            k=1
        ).astype(bool)
    )

    pairs = []

    for column in upper_triangle.columns:

        correlated_features = upper_triangle[
            column
        ].dropna()

        for other_feature, value in (
            correlated_features.items()
        ):

            if value >= 0.90:
                pairs.append({
                    "Feature_1": other_feature,
                    "Feature_2": column,
                    "Absolute_Correlation": value,
                })

    correlation_df = pd.DataFrame(
        pairs,
        columns=[
            "Feature_1",
            "Feature_2",
            "Absolute_Correlation",
        ]
    )

    if not correlation_df.empty:
        correlation_df = correlation_df.sort_values(
            "Absolute_Correlation",
            ascending=False
        )

        print(
            correlation_df.round(4).to_string(
                index=False
            )
        )
    else:
        print("No feature pairs with correlation >= 0.90.")

    correlation_path = os.path.join(
        REPORT_DIR,
        "stage2_market_feature_correlations.csv"
    )

    correlation_df.to_csv(
        correlation_path,
        index=False
    )

    # -------------------------------------------------
    # 4. Permutation importance
    # -------------------------------------------------

    print("\n" + "=" * 65)
    print("VALIDATION PERMUTATION IMPORTANCE")
    print("=" * 65)

    result = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="f1_macro",
        n_repeats=5,
        random_state=42,
        n_jobs=1,
    )

    permutation_df = pd.DataFrame({
        "Feature": features,
        "Mean_Importance": result.importances_mean,
        "Std_Importance": result.importances_std,
    })

    permutation_df = permutation_df.sort_values(
        "Mean_Importance",
        ascending=False
    ).reset_index(drop=True)

    print(
        permutation_df.head(25).round(5).to_string(
            index=False
        )
    )

    permutation_path = os.path.join(
        REPORT_DIR,
        "stage2_market_permutation_importance.csv"
    )

    permutation_df.to_csv(
        permutation_path,
        index=False
    )

    # -------------------------------------------------
    # 5. Additional feature summary
    # -------------------------------------------------

    additional_importance = importance_df[
        importance_df["Feature_Group"]
        == "Additional Market Features"
    ]

    print("\nAdditional market feature ranking:")
    print(
        additional_importance[
            [
                "Feature",
                "Importance",
                "Importance_Percent",
            ]
        ].round(4).to_string(index=False)
    )

    print("\nReports saved:")
    print(importance_path)
    print(group_path)
    print(correlation_path)
    print(permutation_path)

    print("\nFeature analysis completed.")
    print("No model was modified.")


if __name__ == "__main__":
    main()
