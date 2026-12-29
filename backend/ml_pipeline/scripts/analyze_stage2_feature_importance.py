
from pathlib import Path

import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    BASE_DIR
    / "ml_pipeline/models/binary_direction_candidates"
    / "binary_5d_CatBoost_regime_candidate.joblib"
)

REPORT_DIR = (
    BASE_DIR / "ml_pipeline/data/reports"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading Stage 2 model...")

package = joblib.load(MODEL_PATH)

model = package["model"]
features = package["features"]

print("Model:", package.get("selected_model"))
print("Number of features:", len(features))

# --------------------------------------------------
# FEATURE IMPORTANCE
# --------------------------------------------------

print("\nCalculating feature importance...")

importance = model.get_feature_importance()

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance,
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False,
).reset_index(drop=True)

importance_df["Rank"] = (
    importance_df.index + 1
)

importance_df = importance_df[
    ["Rank", "Feature", "Importance"]
]

print("\n" + "=" * 65)
print("STAGE 2 CATBOOST FEATURE IMPORTANCE")
print("=" * 65)

print(importance_df.to_string(index=False))

# --------------------------------------------------
# GROUP FEATURE IMPORTANCE
# --------------------------------------------------

regime_features = {
    "REGIME_LOW_VOL",
    "REGIME_HIGH_VOL",
    "REGIME_POSITIVE_NIFTY",
    "REGIME_NEGATIVE_NIFTY",
    "VOL_NIFTY_INTERACTION",
    "ABS_NIFTY_TREND",
    "VOLATILITY_TREND_STRENGTH",
}

importance_df["Feature_Group"] = (
    importance_df["Feature"].apply(
        lambda feature:
        "Regime Features"
        if feature in regime_features
        else "Original Features"
    )
)

group_summary = (
    importance_df.groupby("Feature_Group")["Importance"]
    .agg(["sum", "mean", "count"])
    .sort_values("sum", ascending=False)
)

total_importance = importance_df["Importance"].sum()

print("\n" + "=" * 65)
print("FEATURE GROUP CONTRIBUTION")
print("=" * 65)

print(group_summary.to_string())

print("\nPercentage contribution:")

for group, row in group_summary.iterrows():
    percentage = (
        row["sum"] / total_importance * 100
        if total_importance else 0
    )

    print(f"{group}: {percentage:.2f}%")

# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

importance_path = (
    REPORT_DIR / "stage2_feature_importance_5d.csv"
)

group_path = (
    REPORT_DIR / "stage2_feature_group_importance_5d.csv"
)

importance_df.to_csv(
    importance_path,
    index=False,
)

group_summary.to_csv(group_path)

print("\nReports saved:")
print(importance_path)
print(group_path)

print("\nFeature importance analysis completed.")
print("Original model was not modified.")
