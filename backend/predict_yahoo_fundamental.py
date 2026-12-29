
import json
from pathlib import Path

import pandas as pd
import yfinance as yf
import joblib


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

MODEL_DIR = Path.home() / "infosys_Sample" / "models"

MODEL_PATH = MODEL_DIR / "fundamental_random_forest.joblib"
INFO_PATH = MODEL_DIR / "model_info.json"

COMPANY = "Infosys Limited"
SYMBOL = "INFY.NS"
INPUT_YEAR = 2026

FEATURES = [
    "revenue",
    "profit",
    "pbt",
    "assets",
    "cfo"
]


# --------------------------------------------------
# 2. LOAD TRAINED MODEL
# --------------------------------------------------

print("\nLoading trained Random Forest model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not INFO_PATH.exists():
    raise FileNotFoundError(f"Model metadata not found: {INFO_PATH}")

model = joblib.load(MODEL_PATH)

with open(INFO_PATH, "r", encoding="utf-8") as file:
    model_info = json.load(file)

print("Model loaded successfully!")
print("Model:", model_info.get("model_name"))


# --------------------------------------------------
# 3. FETCH YAHOO FINANCE DATA
# --------------------------------------------------

print("\nFetching Yahoo Finance data...")

stock = yf.Ticker(SYMBOL)

income = stock.income_stmt
balance = stock.balance_sheet
cashflow = stock.cashflow

currency = stock.get_info().get("financialCurrency")

print("Company:", COMPANY)
print("Symbol:", SYMBOL)
print("Financial currency:", currency)
print("Input financial year:", INPUT_YEAR)


# --------------------------------------------------
# 4. EXTRACT FINANCIAL VALUES
# --------------------------------------------------

def get_fy_value(statement, fields, year):

    for field in fields:

        if field not in statement.index:
            continue

        dates = [
            date for date in statement.columns
            if pd.Timestamp(date).year == year
            and pd.Timestamp(date).month == 3
        ]

        if not dates:
            continue

        value = statement.loc[field, dates[0]]

        if pd.notna(value):
            return float(value), field

    raise ValueError(
        f"Financial data unavailable: {fields}, FY{year}"
    )


revenue_raw, revenue_field = get_fy_value(
    income, ["Total Revenue"], INPUT_YEAR
)

profit_raw, profit_field = get_fy_value(
    income,
    [
        "Net Income Including Noncontrolling Interests",
        "Net Income"
    ],
    INPUT_YEAR
)

pbt_raw, pbt_field = get_fy_value(
    income, ["Pretax Income"], INPUT_YEAR
)

assets_raw, assets_field = get_fy_value(
    balance, ["Total Assets"], INPUT_YEAR
)

cfo_raw, cfo_field = get_fy_value(
    cashflow, ["Operating Cash Flow"], INPUT_YEAR
)


# --------------------------------------------------
# 5. CURRENCY CONVERSION
# --------------------------------------------------

if currency == "INR":

    income_rate = 1.0
    asset_rate = 1.0

elif currency == "USD":

    fx = yf.Ticker("USDINR=X")

    history = fx.history(
        start=f"{INPUT_YEAR - 1}-04-01",
        end=f"{INPUT_YEAR}-04-02"
    )

    if history.empty:
        raise ValueError("Exchange-rate data unavailable")

    income_rate = float(history["Close"].mean())

    eligible = history[
        history.index.date
        <= pd.Timestamp(
            f"{INPUT_YEAR}-03-31"
        ).date()
    ]

    if eligible.empty:
        raise ValueError("Year-end exchange rate unavailable")

    asset_rate = float(eligible["Close"].iloc[-1])

else:
    raise ValueError(
        f"Unsupported financial currency: {currency}"
    )


# --------------------------------------------------
# 6. CONVERT TO INR CRORE
# --------------------------------------------------

yahoo_features = {
    "revenue": revenue_raw / 10000000 * income_rate,
    "profit": profit_raw / 10000000 * income_rate,
    "pbt": pbt_raw / 10000000 * income_rate,
    "assets": assets_raw / 10000000 * asset_rate,
    "cfo": cfo_raw / 10000000 * income_rate
}

print("\nYahoo financial fields:")
print("Revenue:", revenue_field)
print("Profit:", profit_field)
print("PBT:", pbt_field)
print("Assets:", assets_field)
print("CFO:", cfo_field)

print("\nYahoo features in INR crore:")

for feature, value in yahoo_features.items():
    print(f"{feature}: {value:,.2f}")


# --------------------------------------------------
# 7. PREPARE MODEL INPUT
# --------------------------------------------------

input_df = pd.DataFrame(
    [yahoo_features],
    columns=FEATURES
)

print("\nInput supplied to trained model:")
print(input_df.to_string(index=False))


# --------------------------------------------------
# 8. PREDICTION
# --------------------------------------------------

prediction = model.predict(input_df)[0]

print("\n" + "=" * 45)
print("FUNDAMENTAL ANALYSIS PREDICTION")
print("=" * 45)

print("Company:", COMPANY)
print("Input financial year:", INPUT_YEAR)
print("Predicted financial year:", INPUT_YEAR + 1)
print("Predicted category:", prediction)

if hasattr(model, "predict_proba"):

    probabilities = model.predict_proba(input_df)[0]

    print("\nPrediction probabilities:")

    for category, probability in zip(
        model.classes_, probabilities
    ):
        print(
            f"{category}: {probability * 100:.2f}%"
        )

print("\nPrediction completed using the original saved model.")
print("Model retraining: NOT performed.")
