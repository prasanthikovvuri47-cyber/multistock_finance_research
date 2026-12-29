
from pathlib import Path
import json
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parents[1]

DATA_DIR = BASE / "data/processed/technical"
REPORT_DIR = BASE / "data/reports"

HORIZONS = [5, 10, 20]

TARGETS = ["Downward", "Sideways", "Upward"]

results = {}

for horizon in HORIZONS:
    path = DATA_DIR / f"training_{horizon}d.csv"
    df = pd.read_csv(path, parse_dates=["Date"])

    feature_cols = [
        c for c in df.columns
        if c not in [
            "Date", "Symbol", "Horizon",
            "Future_Return", "Target"
        ]
    ]

    numeric = df[feature_cols].select_dtypes(
        include=[np.number]
    )

    missing = int(numeric.isna().sum().sum())
    infinite = int(
        np.isinf(numeric.to_numpy()).sum()
    )

    unexpected_targets = sorted(
        set(df["Target"].dropna().unique()) - set(TARGETS)
    )

    duplicate_keys = int(
        df.duplicated(["Date", "Symbol"]).sum()
    )

    invalid_horizon = int(
        (df["Horizon"] != horizon).sum()
    )

    class_counts = (
        df["Target"].value_counts().to_dict()
    )

    results[str(horizon)] = {
        "rows": len(df),
        "features": len(feature_cols),
        "missing_feature_values": missing,
        "infinite_feature_values": infinite,
        "duplicate_date_symbol_pairs": duplicate_keys,
        "invalid_horizon_rows": invalid_horizon,
        "unexpected_targets": unexpected_targets,
        "class_counts": class_counts,
        "first_date": str(df["Date"].min().date()),
        "last_date": str(df["Date"].max().date()),
        "status": "PASSED" if (
            missing == 0
            and infinite == 0
            and duplicate_keys == 0
            and invalid_horizon == 0
            and len(unexpected_targets) == 0
        ) else "WARNING"
    }

    print(f"\n{horizon}-DAY AUDIT")
    for key, value in results[str(horizon)].items():
        print(f"{key}: {value}")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

report_path = REPORT_DIR / "training_data_audit.json"

with open(report_path, "w", encoding="utf-8") as file:
    json.dump(results, file, indent=4)

print("\nAudit report saved:", report_path)
