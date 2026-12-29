
import json
import yfinance as yf
import pandas as pd
from datetime import timedelta

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_PATH = (
    r"C:\Users\PRASANTHI\Downloads"
    r"\Phddata-main\Phddata-main\data\f"
)

COMPANIES = {
    "INFY": "INFY.NS",
    "TCS": "TCS.NS",
    "RELIANCE": "RELIANCE.NS"
}

YEARS = [2023, 2024, 2025, 2026]

CRORE_CONVERSION = 10000000

# --------------------------------------------------
# USD TO INR EXCHANGE RATE
# --------------------------------------------------

def get_exchange_rates(year):

    end_date = pd.Timestamp(f"{year}-03-31")

    start_date = end_date - timedelta(days=365)

    fx = yf.Ticker("USDINR=X").history(
        start=start_date.strftime("%Y-%m-%d"),
        end=(end_date + timedelta(days=1)).strftime("%Y-%m-%d"),
        auto_adjust=False
    )

    if fx.empty:
        raise ValueError(f"Exchange rate unavailable for FY{year}")

    average_rate = fx["Close"].dropna().mean()

    valid_rates = fx.loc[
        fx.index.date <= end_date.date(), "Close"
    ].dropna()

    if valid_rates.empty:
        raise ValueError(f"Year-end exchange rate unavailable for FY{year}")

    year_end_rate = valid_rates.iloc[-1]

    return average_rate, year_end_rate


# --------------------------------------------------
# CURRENCY CONVERSION
# --------------------------------------------------

def convert_to_inr_crore(value, currency, year, rate_type):

    if pd.isna(value):
        return None

    if currency == "INR":
        return value / CRORE_CONVERSION

    if currency == "USD":

        average_rate, year_end_rate = get_exchange_rates(year)

        if rate_type == "average":
            rate = average_rate
        else:
            rate = year_end_rate

        return (value * rate) / CRORE_CONVERSION

    raise ValueError(f"Unsupported financial currency: {currency}")


# --------------------------------------------------
# LOAD PHYDATA
# --------------------------------------------------

def load_phddata(company):

    path = f"{BASE_PATH}\\{company}.json"

    with open(path, "r") as file:
        data = json.load(file)

    financials = data["b"]["consolidated"]["k"]

    result = {}

    for feature in ["revenue", "profit", "pbt", "assets", "cfo"]:

        result[feature] = dict(
            zip(data["years"], financials[feature])
        )

    return result


# --------------------------------------------------
# GET YAHOO FINANCE VALUE
# --------------------------------------------------

def get_yahoo_value(statement, field, date):

    if field not in statement.index:
        return None

    value = statement.loc[field, date]

    if pd.isna(value):
        return None

    return float(value)


# --------------------------------------------------
# VALIDATE ONE COMPANY
# --------------------------------------------------

def validate_company(company, symbol):

    print("\n" + "=" * 85)
    print("COMPANY:", company)
    print("=" * 85)

    phd = load_phddata(company)

    stock = yf.Ticker(symbol)

    info = stock.get_info()

    currency = info.get("financialCurrency")

    print("Financial currency:", currency)

    income = stock.income_stmt
    balance = stock.balance_sheet
    cashflow = stock.cashflow

    statements = {
        "revenue": (income, "Total Revenue", "average"),
        "profit": (
            income,
            "Net Income Including Noncontrolling Interests",
            "average"
        ),
        "pbt": (income, "Pretax Income", "average"),
        "assets": (balance, "Total Assets", "year_end"),
        "cfo": (cashflow, "Operating Cash Flow", "average")
    }

    rows = []

    for year in YEARS:

        date_matches = [
            date for date in income.columns
            if date.year == year
        ]

        if not date_matches:
            print(f"\nFY{year}: Yahoo income statement unavailable")
            continue

        date = date_matches[0]

        for feature, (statement, field, rate_type) in statements.items():

            raw_value = get_yahoo_value(statement, field, date)

            yahoo_value = None

            if raw_value is not None:
                yahoo_value = convert_to_inr_crore(
                    raw_value,
                    currency,
                    year,
                    rate_type
                )

            phd_value = phd[feature].get(year)

            if phd_value is not None and pd.isna(phd_value):
                phd_value = None

            if phd_value is not None and yahoo_value is not None:
                difference = yahoo_value - phd_value

                difference_percent = (
                    difference / abs(phd_value)
                ) * 100 if phd_value != 0 else None

            else:
                difference = None
                difference_percent = None

            rows.append({
                "Company": company,
                "Year": year,
                "Feature": feature,
                "Phddata": phd_value,
                "Yahoo_INR_Crore": yahoo_value,
                "Difference": difference,
                "Difference_Percent": difference_percent
            })

    result = pd.DataFrame(rows)

    print("\nDETAILED COMPARISON:")

    print(result.to_string(
        index=False,
        float_format=lambda x: f"{x:,.2f}"
    ))

    return result


# --------------------------------------------------
# RUN ALL COMPANIES
# --------------------------------------------------

all_results = []

for company, symbol in COMPANIES.items():

    result = validate_company(company, symbol)

    all_results.append(result)

final_df = pd.concat(all_results, ignore_index=True)

# Save report
output_file = "consolidated_validation_report.csv"

final_df.to_csv(output_file, index=False)

print("\n" + "=" * 85)
print("VALIDATION COMPLETED")
print("=" * 85)

print("Report saved:", output_file)

print("\nAVERAGE ABSOLUTE DIFFERENCE BY FEATURE:")

summary = (
    final_df.dropna(subset=["Difference_Percent"])
    .groupby("Feature")["Difference_Percent"]
    .apply(lambda values: values.abs().mean())
)

print(summary.round(2))
