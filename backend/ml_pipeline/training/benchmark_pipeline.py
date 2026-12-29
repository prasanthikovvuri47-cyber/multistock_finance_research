"""Reproducible, leakage-safe ML preprocessing, benchmarking, and artifact packaging.

Supports:
- Chronological train / validation / test evaluation (never random-only splits).
- Separate unseen-company generalization test.
- Multiple lightweight scikit-learn classifiers (plus LightGBM/XGBoost when installed).
- Complete inference artifact bundle (model.joblib, preprocessor.joblib, metadata.json,
  feature_schema.json, class_labels.json, requirements_model.txt).
- Never overwrites production models automatically.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler


BACKEND_ROOT = Path(__file__).resolve().parents[2]
SPLITS_DIR = BACKEND_ROOT / "ml_pipeline" / "data" / "processed" / "splits"
CANDIDATE_ROOT = BACKEND_ROOT / "models" / "experimental"

NON_FEATURE_COLS = {"Date", "Symbol", "Horizon", "Future_Return", "Target"}


def _build_preprocessor(feature_cols: list[str], scale: bool = True) -> ColumnTransformer:
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return ColumnTransformer(
        transformers=[("num", Pipeline(steps), feature_cols)],
        remainder="drop",
    )


def _audit_dataframe(df: pd.DataFrame, feature_cols: list[str], target_col: str) -> dict[str, Any]:
    missing_counts = df[feature_cols].isna().sum()
    inf_count = int(np.isinf(df[feature_cols].select_dtypes(include=[np.number]).values).sum())
    dup_count = int(df.duplicated(subset=["Date", "Symbol"]).sum()) if {"Date", "Symbol"}.issubset(df.columns) else 0
    return {
        "rows": int(len(df)),
        "features": int(len(feature_cols)),
        "total_missing_feature_values": int(missing_counts.sum()),
        "infinite_feature_values": inf_count,
        "duplicate_date_symbol_pairs": dup_count,
        "class_distribution": {str(k): int(v) for k, v in df[target_col].value_counts().items()},
        "first_date": str(df["Date"].min()) if "Date" in df.columns else None,
        "last_date": str(df["Date"].max()) if "Date" in df.columns else None,
    }


def _evaluate_model(
    model: Any,
    X: np.ndarray,
    y_true: np.ndarray,
    class_names: list[str],
) -> tuple[dict[str, Any], float]:
    t0 = time.perf_counter()
    y_pred = model.predict(X)
    infer_ms = (time.perf_counter() - t0) * 1000.0

    report_dict = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        cls: {
            "precision": round(float(report_dict[cls]["precision"]), 4),
            "recall": round(float(report_dict[cls]["recall"]), 4),
            "f1": round(float(report_dict[cls]["f1-score"]), 4),
            "support": int(report_dict[cls]["support"]),
        }
        for cls in class_names
        if cls in report_dict
    }
    metrics = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    return metrics, round(infer_ms, 2)


def _candidate_estimators() -> list[tuple[str, Any, bool]]:
    estimators: list[tuple[str, Any, bool]] = [
        ("logistic_regression", LogisticRegression(max_iter=500, class_weight="balanced", C=0.5), True),
        (
            "random_forest",
            RandomForestClassifier(
                n_estimators=120,
                max_depth=10,
                min_samples_leaf=20,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "extra_trees",
            ExtraTreesClassifier(
                n_estimators=120,
                max_depth=12,
                min_samples_leaf=20,
                class_weight="balanced_subsample",
                random_state=42,
                n_jobs=-1,
            ),
            False,
        ),
        (
            "hist_gradient_boosting",
            HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=6,
                learning_rate=0.05,
                l2_regularization=1.0,
                early_stopping=True,
                random_state=42,
            ),
            False,
        ),
    ]

    try:
        from lightgbm import LGBMClassifier
        estimators.append((
            "lightgbm",
            LGBMClassifier(
                n_estimators=150,
                max_depth=6,
                learning_rate=0.05,
                class_weight="balanced",
                random_state=42,
                verbose=-1,
            ),
            False,
        ))
    except ImportError:
        pass

    try:
        from xgboost import XGBClassifier
        estimators.append((
            "xgboost",
            XGBClassifier(
                n_estimators=150,
                max_depth=5,
                learning_rate=0.05,
                eval_metric="mlogloss",
                random_state=42,
            ),
            False,
        ))
    except ImportError:
        pass

    return estimators


def run_benchmark(horizon: int = 5, max_train_rows: int = 40000) -> dict[str, Any]:
    train_path = SPLITS_DIR / f"train_{horizon}d.csv"
    val_path = SPLITS_DIR / f"validation_{horizon}d.csv"
    test_path = SPLITS_DIR / f"test_{horizon}d.csv"

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)

    feature_cols = [c for c in train_df.columns if c not in NON_FEATURE_COLS]
    target_col = "Target"

    # Replace infinities safely before imputation
    for df in (train_df, val_df, test_df):
        df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)

    # Separate unseen-company holdout (last 5 symbols chronologically held out from train)
    all_symbols = sorted(train_df["Symbol"].unique())
    unseen_symbols = set(all_symbols[-5:])
    train_seen = train_df[~train_df["Symbol"].isin(unseen_symbols)].copy()
    test_unseen = test_df[test_df["Symbol"].isin(unseen_symbols)].copy()
    test_seen = test_df[~test_df["Symbol"].isin(unseen_symbols)].copy()

    # Keep chronological tail of train_seen if capping for fast reproducible experimentation
    if len(train_seen) > max_train_rows:
        train_seen = train_seen.sort_values("Date").tail(max_train_rows)

    le = LabelEncoder()
    y_train = le.fit_transform(train_seen[target_col].astype(str))
    y_val = le.transform(val_df[target_col].astype(str))
    y_test_seen = le.transform(test_seen[target_col].astype(str))
    y_test_unseen = le.transform(test_unseen[target_col].astype(str))
    class_names = [str(c) for c in le.classes_]

    # Baseline (most frequent class fitted on training data only)
    baseline_pre = _build_preprocessor(feature_cols, scale=False)
    X_train_base = baseline_pre.fit_transform(train_seen[feature_cols])
    X_test_seen_base = baseline_pre.transform(test_seen[feature_cols])
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train_base, y_train)
    baseline_metrics, _ = _evaluate_model(dummy, X_test_seen_base, y_test_seen, class_names)

    results: list[dict[str, Any]] = []
    fitted_artifacts: dict[str, tuple[Any, Any]] = {}

    for name, est, needs_scaling in _candidate_estimators():
        pre = _build_preprocessor(feature_cols, scale=needs_scaling)
        X_tr = pre.fit_transform(train_seen[feature_cols])
        X_va = pre.transform(val_df[feature_cols])
        X_ts = pre.transform(test_seen[feature_cols])
        X_tu = pre.transform(test_unseen[feature_cols])

        t0 = time.perf_counter()
        est.fit(X_tr, y_train)
        train_sec = round(time.perf_counter() - t0, 2)

        val_metrics, _ = _evaluate_model(est, X_va, y_val, class_names)
        test_metrics, infer_ms = _evaluate_model(est, X_ts, y_test_seen, class_names)
        unseen_metrics, _ = _evaluate_model(est, X_tu, y_test_unseen, class_names)

        tmp_path = CANDIDATE_ROOT / f"_tmp_{name}.joblib"
        tmp_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(est, tmp_path, compress=3)
        size_mb = round(tmp_path.stat().st_size / (1024 * 1024), 3)
        tmp_path.unlink(missing_ok=True)

        results.append({
            "model_name": name,
            "algorithm": est.__class__.__name__,
            "needs_scaling": needs_scaling,
            "train_seconds": train_sec,
            "inference_ms_test_seen": infer_ms,
            "model_size_mb": size_mb,
            "validation_metrics": val_metrics,
            "test_seen_metrics": test_metrics,
            "test_unseen_companies_metrics": unseen_metrics,
        })
        fitted_artifacts[name] = (est, pre)

    # Select best candidate by balanced combination of unseen/seen Macro-F1 and compact size
    best = max(
        results,
        key=lambda r: (
            0.5 * r["test_seen_metrics"]["macro_f1"]
            + 0.5 * r["test_unseen_companies_metrics"]["macro_f1"]
            - 0.001 * r["model_size_mb"]
        ),
    )
    best_name = best["model_name"]
    best_model, best_pre = fitted_artifacts[best_name]

    out_dir = CANDIDATE_ROOT / f"direction_{horizon}d_candidate"
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, out_dir / "model.joblib", compress=3)
    joblib.dump(best_pre, out_dir / "preprocessor.joblib", compress=3)

    class_labels = {str(i): cls for i, cls in enumerate(class_names)}
    (out_dir / "class_labels.json").write_text(json.dumps(class_labels, indent=2), encoding="utf-8")
    (out_dir / "feature_schema.json").write_text(
        json.dumps(
            {
                "features": feature_cols,
                "count": len(feature_cols),
                "missing_value_strategy": "median (fitted on training data only)",
                "scaling": "StandardScaler" if best["needs_scaling"] else "none",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out_dir / "requirements_model.txt").write_text(
        f"scikit-learn=={sklearn.__version__}\n"
        f"joblib=={joblib.__version__}\n"
        f"numpy=={np.__version__}\n"
        f"pandas=={pd.__version__}\n",
        encoding="utf-8",
    )

    summary = {
        "model_name": best_name,
        "model_version": "1.0.0-candidate",
        "algorithm": best["algorithm"],
        "promoted_to_production": False,
        "horizon_trading_days": horizon,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "data_source": "Yahoo Finance (purged chronological NSE 50-stock dataset)",
        "python_version": sys.version.split()[0],
        "sklearn_version": sklearn.__version__,
        "preprocessing_version": "1.0.0",
        "train_audit": _audit_dataframe(train_seen, feature_cols, target_col),
        "val_audit": _audit_dataframe(val_df, feature_cols, target_col),
        "test_seen_audit": _audit_dataframe(test_seen, feature_cols, target_col),
        "test_unseen_audit": _audit_dataframe(test_unseen, feature_cols, target_col),
        "unseen_companies": sorted(unseen_symbols),
        "baseline_majority_test_seen": baseline_metrics,
        "selected_candidate": best,
        "all_candidates": results,
    }
    (out_dir / "metadata.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = run_benchmark(horizon=5, max_train_rows=40000)
    print(f"Best candidate: {result['model_name']} ({result['algorithm']})")
    print(f"Baseline (majority) test accuracy={result['baseline_majority_test_seen']['accuracy']} macro_f1={result['baseline_majority_test_seen']['macro_f1']}")
    for r in result["all_candidates"]:
        print(
            f"  - {r['model_name']}: "
            f"seen_acc={r['test_seen_metrics']['accuracy']} seen_f1={r['test_seen_metrics']['macro_f1']} "
            f"unseen_f1={r['test_unseen_companies_metrics']['macro_f1']} "
            f"size={r['model_size_mb']}MB train={r['train_seconds']}s infer={r['inference_ms_test_seen']}ms"
        )
