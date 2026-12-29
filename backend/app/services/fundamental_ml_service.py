
import os
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone

from app.services.stock_data_service import (
    validate_symbol,
    get_financial_statements
)


# ==========================================================
# CONFIGURATION
# ==========================================================

DATA_SOURCE = "Yahoo Finance"

PORTABLE_MODEL_DIR = (
    Path(__file__).resolve().parents[2]
    / "models"
    / "fundamental"
    / "production"
)

def _resolve_model_dir() -> Path:
    env_dir = os.getenv("FUNDAMENTAL_ML_MODEL_DIR")
    if env_dir:
        return Path(env_dir)
    if (PORTABLE_MODEL_DIR / "model.joblib").exists() or (PORTABLE_MODEL_DIR / "fundamental_normalized_best.joblib").exists():
        return PORTABLE_MODEL_DIR
    return Path.home() / "infosys_Sample" / "models"

MODEL_DIR = _resolve_model_dir()

MODEL_PATH = (
    MODEL_DIR / "model.joblib"
    if (MODEL_DIR / "model.joblib").exists()
    else MODEL_DIR / "fundamental_normalized_best.joblib"
)
METADATA_PATH = (
    MODEL_DIR / "metadata.json"
    if (MODEL_DIR / "metadata.json").exists()
    else MODEL_DIR / "normalized_model_info.json"
)

FEATURES = [
    "profit_margin",
    "ROA",
    "pbt_margin",
    "cfo_margin"
]


# ==========================================================
# LOAD SAVED MODEL
# ==========================================================

def load_fundamental_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Fundamental ML model not found: {MODEL_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    if not hasattr(model, "predict"):
        raise ValueError("Invalid fundamental ML model.")

    if not hasattr(model, "predict_proba"):
        raise ValueError(
            "The saved model does not support probabilities."
        )

    metadata = {}

    if METADATA_PATH.exists():

        with open(METADATA_PATH, "r") as file:
            metadata = json.load(file)

        saved_features = metadata.get("features")

        if saved_features != FEATURES:
            raise ValueError(
                "Model feature configuration does not match."
            )

    return model, metadata


# ==========================================================
# EXTRACT LATEST FINANCIAL VALUE
# ==========================================================

def get_latest_financial_value(statement, possible_names):

    if statement is None or statement.empty:
        return {
            "value": None,
            "period": None,
            "matched_row": None
        }

    for row_name in possible_names:

        if row_name not in statement.index:
            continue

        values = statement.loc[row_name]

        if isinstance(values, pd.DataFrame):
            values = values.iloc[0]

        values = pd.to_numeric(
            values,
            errors="coerce"
        ).dropna()

        if values.empty:
            continue

        # Select the latest reporting period.
        periods = list(values.index)

        periods.sort(
            key=lambda period: pd.to_datetime(
                period,
                errors="coerce"
            ),
            reverse=True
        )

        latest_period = periods[0]
        latest_value = float(values.loc[latest_period])

        return {
            "value": latest_value,
            "period": str(latest_period),
            "matched_row": row_name
        }

    return {
        "value": None,
        "period": None,
        "matched_row": None
    }


# ==========================================================
# FETCH REQUIRED FINANCIAL METRICS
# ==========================================================

def fetch_fundamental_metrics(symbol):

    statements = get_financial_statements(symbol)

    income_statement = statements.get("income_statement")
    balance_sheet = statements.get("balance_sheet")
    cash_flow = statements.get("cash_flow")

    # Revenue
    revenue_data = get_latest_financial_value(
        income_statement,
        [
            "Total Revenue",
            "Operating Revenue",
            "Revenue"
        ]
    )

    # Net income including non-controlling interests
    profit_data = get_latest_financial_value(
        income_statement,
        [
            "Net Income Including Noncontrolling Interests",
            "Net Income From Continuing Operation Net Minority Interest",
            "Net Income",
            "Net Income Common Stockholders"
        ]
    )

    # Profit before tax
    pbt_data = get_latest_financial_value(
        income_statement,
        [
            "Pretax Income",
            "Income Before Tax",
            "Earnings Before Tax"
        ]
    )

    # Total assets
    assets_data = get_latest_financial_value(
        balance_sheet,
        [
            "Total Assets"
        ]
    )

    # Cash flow from operating activities
    cfo_data = get_latest_financial_value(
        cash_flow,
        [
            "Operating Cash Flow",
            "Cash Flow From Continuing Operating Activities",
            "Operating Cash Flow Continuing Operations"
        ]
    )

    metrics = {
        "revenue": revenue_data["value"],
        "profit": profit_data["value"],
        "pbt": pbt_data["value"],
        "assets": assets_data["value"],
        "cfo": cfo_data["value"]
    }

    periods = {
        revenue_data["period"],
        profit_data["period"],
        pbt_data["period"],
        assets_data["period"],
        cfo_data["period"]
    }

    periods.discard(None)

    # Ensure statements refer to the same financial year.
    period_years = set()

    for period in periods:

        parsed_period = pd.to_datetime(
            period,
            errors="coerce"
        )

        if pd.notna(parsed_period):
            period_years.add(parsed_period.year)

    if len(period_years) > 1:
        raise ValueError(
            "Yahoo Finance statements have different reporting "
            f"years: {sorted(period_years)}. "
            "Prediction stopped to avoid mismatched data."
        )

    # Essential values needed for ratios.
    required = ["revenue", "profit", "assets"]

    missing = [
        key for key in required
        if metrics[key] is None
    ]

    if missing:
        raise ValueError(
            "Required Yahoo Finance values are unavailable: "
            + ", ".join(missing)
        )

    if metrics["revenue"] <= 0:
        raise ValueError("Revenue must be positive.")

    if metrics["assets"] <= 0:
        raise ValueError("Total assets must be positive.")

    return {
        "metrics": metrics,
        "reporting_period": (
            sorted(period_years)[0]
            if period_years else None
        ),
        "matched_rows": {
            "revenue": revenue_data["matched_row"],
            "profit": profit_data["matched_row"],
            "pbt": pbt_data["matched_row"],
            "assets": assets_data["matched_row"],
            "cfo": cfo_data["matched_row"]
        }
    }


# ==========================================================
# CALCULATE NORMALIZED FEATURES
# ==========================================================

def calculate_normalized_features(metrics):

    revenue = metrics["revenue"]
    profit = metrics["profit"]
    pbt = metrics["pbt"]
    assets = metrics["assets"]
    cfo = metrics["cfo"]

    features = {
        "profit_margin": (
            profit / revenue
        ) * 100,

        "ROA": (
            profit / assets
        ) * 100,

        "pbt_margin": (
            (pbt / revenue) * 100
            if pbt is not None else np.nan
        ),

        "cfo_margin": (
            (cfo / revenue) * 100
            if cfo is not None else np.nan
        )
    }

    return pd.DataFrame(
        [features],
        columns=FEATURES
    )


# ==========================================================
# RUN FUNDAMENTAL ML ANALYSIS
# ==========================================================

def run_fundamental_ml_analysis(symbol):

    symbol = validate_symbol(symbol)

    retrieved_at = datetime.now(
        timezone.utc
    ).isoformat()

    # Load the saved model. No training takes place here.
    model, metadata = load_fundamental_model()

    # Fetch actual Yahoo Finance financial statements.
    financial_data = fetch_fundamental_metrics(symbol)

    metrics = financial_data["metrics"]

    # Calculate the same features used during training.
    input_features = calculate_normalized_features(
        metrics
    )

    # Generate prediction.
    prediction = model.predict(input_features)[0]

    probabilities = model.predict_proba(
        input_features
    )[0]

    classes = model.classes_

    probability_result = {
        str(category): round(
            float(probability) * 100,
            2
        )
        for category, probability in zip(
            classes,
            probabilities
        )
    }

    return {
        "symbol": symbol,

        "prediction": {
            "category": str(prediction),
            "probabilities": probability_result
        },

        "financial_data": metrics,

        "normalized_features": {
            key: (
                None if pd.isna(value)
                else round(float(value), 4)
            )
            for key, value in input_features.iloc[0].items()
        },

        "reporting_period": financial_data[
            "reporting_period"
        ],

        "matched_yahoo_rows": financial_data[
            "matched_rows"
        ],

        "model_information": {
            "model_name": metadata.get(
                "model_name",
                "Normalized Random Forest"
            ),
            "accuracy": metadata.get("accuracy"),
            "macro_f1": metadata.get("macro_f1"),
            "training_period": metadata.get(
                "training_period"
            ),
            "testing_period": metadata.get(
                "testing_period"
            )
        },

        "metadata": {
            "source": DATA_SOURCE,
            "retrieved_at": retrieved_at,
            "model_path": str(MODEL_PATH)
        }
    }
