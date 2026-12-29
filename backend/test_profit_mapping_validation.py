
import json
import yfinance as yf
import pandas as pd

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

for company, symbol in COMPANIES.items():

    print("\n" + "=" * 70)
    print("COMPANY:", company)
    print("=" * 70)

    # Load Phddata
    with open(f"{BASE_PATH}\\{company}.json", "r") as file:
        data = json.load(file)

    phd_values = dict(
        zip(data["years"], data["b"]["consolidated"]["k"]["profit"])
    )

    # Load Yahoo Finance
    stock = yf.Ticker(symbol)
    info = stock.get_info()
    currency = info.get("financialCurrency")

    income = stock.income_stmt

    print("Financial currency:", currency)

    for year in YEARS:

        date_matches = [
            date for date in income.columns
            if date.year == year
        ]

        if not date_matches:
            print(f"\nFY{year}: Yahoo data unavailable")
            continue

        date = date_matches[0]

        print(f"\nFY{year}")
        print("Phddata profit:", phd_values.get(year))

        for field in [
            "Net Income",
            "Net Income Including Noncontrolling Interests"
        ]:

            if field not in income.index:
                print(field, ": unavailable")
                continue

            value = income.loc[field, date]

            print(f"{field} raw value:", value)

        print("Note: Convert values using the appropriate currency")
        print("before comparing them with Phddata INR crore values.")
