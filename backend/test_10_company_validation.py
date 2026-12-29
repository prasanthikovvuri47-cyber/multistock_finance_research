
import json
from pathlib import Path

import pandas as pd
import yfinance as yf


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_FOLDER = Path(
    r"C:\Users\PRASANTHI\Downloads"
    r"\Phddata-main\Phddata-main\data\f"
)

OUTPUT_FILE = "10_company_validation_report.csv"

COMPANIES = {
    "TCS": "TCS.NS",
    "INFY": "INFY.NS",
    "RELIANCE": "RELIANCE.NS",
    "LT": "LT.NS",
    "ITC": "ITC.NS",
    "SUNPHARMA": "SUNPHARMA.NS",
    "MARUTI": "MARUTI.NS",
    "HINDUNILVR": "HINDUNILVR.NS",
    "TITAN": "TITAN.NS",
    "ASIANPAINT": "ASIANPAINT.NS"
}

YEARS = [2024, 2025, 2026]

FEATURES = {
    "revenue": {
        "statement": "income",
        "fields": ["Total Revenue"]
    },
    "profit": {
        "statement": "income",
        "fields": [
            "Net Income Including Noncontrolling Interests",
            "Net Income"
        ]
    },
    "pbt": {
        "statement": "income",
        "fields": ["Pretax Income"]
    },
    "assets": {
        "statement": "balance",
        "fields": ["Total Assets"]
    },
    "cfo": {
        "statement": "cashflow",
        "fields": ["Operating Cash Flow"]
    }
}

fx_cache = {}


# --------------------------------------------------
# LOAD PHYDATA
# --------------------------------------------------

def load_phddata(symbol):

    file_path = DATA_FOLDER / f"{symbol}.json"

    if not file_path.exists():
        print("Phddata file missing:", symbol)
        return None

    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    years = data["years"]
    financials = data["b"]["consolidated"]["k"]

    result = {}

    for feature in FEATURES:

        values = financials.get(feature, [])

        result[feature] = dict(zip(years, values))

    return result


# --------------------------------------------------
# GET YAHOO FINANCIAL STATEMENTS
# --------------------------------------------------

def get_yahoo_statements(symbol):

    stock = yf.Ticker(symbol)

    statements = {
        "income": stock.income_stmt,
        "balance": stock.balance_sheet,
        "cashflow": stock.cashflow
    }

    currency = stock.get_info().get("financialCurrency")

    return statements, currency


# --------------------------------------------------
# GET EXCHANGE RATE
# --------------------------------------------------

def get_exchange_rate(year, currency, rate_type):

    if currency == "INR":
        return 1.0

    if currency != "USD":
        return None

    cache_key = (year, rate_type)

    if cache_key in fx_cache:
        return fx_cache[cache_key]

    fx = yf.Ticker("USDINR=X")

    history = fx.history(
        start=f"{year - 1}-04-01",
        end=f"{year}-04-02"
    )

    if history.empty:
        return None

    if rate_type == "average":
        rate = history["Close"].mean()

    else:
        eligible = history[
            history.index.date <= pd.Timestamp(
                f"{year}-03-31"
            ).date()
        ]

        if eligible.empty:
            return None

        rate = eligible["Close"].iloc[-1]

    fx_cache[cache_key] = float(rate)

    return float(rate)


# --------------------------------------------------
# GET YAHOO VALUE FOR A FINANCIAL YEAR
# --------------------------------------------------

def get_yahoo_value(statement, possible_fields, year):

    for field in possible_fields:

        if field not in statement.index:
            continue

        matching_columns = [
            column for column in statement.columns
            if column.year == year
        ]

        if not matching_columns:
            continue

        # Prefer March year-end when available.
        march_columns = [
            column for column in matching_columns
            if column.month == 3
        ]

        if march_columns:
            selected_date = march_columns[0]
        else:
            selected_date = matching_columns[0]

        value = statement.loc[field, selected_date]

        if pd.isna(value):
            continue

        return float(value), field

    return None, None


# --------------------------------------------------
# MAIN VALIDATION
# --------------------------------------------------

all_results = []

for company, yahoo_symbol in COMPANIES.items():

    print("\n" + "=" * 55)
    print("COMPANY:", company)
    print("YAHOO SYMBOL:", yahoo_symbol)
    print("=" * 55)

    try:

        phd_data = load_phddata(company)

        if phd_data is None:
            continue

        statements, currency = get_yahoo_statements(
            yahoo_symbol
        )

        print("Yahoo financial currency:", currency)

        if currency not in ["INR", "USD"]:
            print("Unsupported or unavailable currency.")
            continue

        for year in YEARS:

            for feature, config in FEATURES.items():

                phd_value = phd_data[feature].get(year)

                statement = statements[
                    config["statement"]
                ]

                yahoo_raw, yahoo_field = get_yahoo_value(
                    statement,
                    config["fields"],
                    year
                )

                if phd_value is None or pd.isna(phd_value):
                    status = "Phddata missing"
                    yahoo_value = None
                    difference = None

                elif yahoo_raw is None:
                    status = "Yahoo value missing"
                    yahoo_value = None
                    difference = None

                else:

                    rate_type = (
                        "closing"
                        if feature == "assets"
                        else "average"
                    )

                    exchange_rate = get_exchange_rate(
                        year,
                        currency,
                        rate_type
                    )

                    if exchange_rate is None:
                        status = "Exchange rate unavailable"
                        yahoo_value = None
                        difference = None

                    else:

                        yahoo_value = (
                            yahoo_raw / 10000000
                        ) * exchange_rate

                        if phd_value == 0:
                            difference = None
                            status = "Zero Phddata value"
                        else:
                            difference = (
                                (yahoo_value - phd_value)
                                / phd_value
                            ) * 100

                            status = "Compared"

                all_results.append({
                    "Company": company,
                    "Year": year,
                    "Feature": feature,
                    "Phddata_Value_INR_Crore": phd_value,
                    "Yahoo_Field": yahoo_field,
                    "Yahoo_Value_INR_Crore": yahoo_value,
                    "Difference_Percent": difference,
                    "Status": status
                })

                print(
                    year,
                    feature,
                    "| Phddata:", phd_value,
                    "| Yahoo:", yahoo_value,
                    "| Difference:", difference,
                    "|", status
                )

    except Exception as error:

        print("Error for", company, ":", error)


# --------------------------------------------------
# SAVE REPORT
# --------------------------------------------------

report = pd.DataFrame(all_results)

if not report.empty:

    report.to_csv(OUTPUT_FILE, index=False)

    print("\n" + "=" * 55)
    print("VALIDATION SUMMARY")
    print("=" * 55)

    summary = (
        report[report["Status"] == "Compared"]
        .groupby("Feature")["Difference_Percent"]
        .apply(lambda values: values.abs().mean())
    )

    print("\nMean Absolute Percentage Difference:")
    print(summary.round(2))

    print("\nCompany-wise comparison counts:")
    print(
        report.groupby(
            ["Company", "Status"]
        ).size()
    )

    print("\nReport saved:", OUTPUT_FILE)

else:
    print("No comparison data was generated.")
