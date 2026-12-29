import yfinance as yf

symbol = "INFY.NS"
stock = yf.Ticker(symbol)

date = "2025-03-31"

income = stock.financials
balance = stock.balance_sheet
cashflow = stock.cashflow

fields = {
    "Revenue": (income, "Total Revenue"),
    "Profit": (income, "Net Income"),
    "PBT": (income, "Pretax Income"),
    "Assets": (balance, "Total Assets"),
    "CFO": (cashflow, "Operating Cash Flow")
}

print("Yahoo Finance FY2025 values")
for name, (statement, field) in fields.items():
    if field in statement.index and date in statement.columns.astype(str):
        print(name, ":", statement.loc[field, date])
    else:
        print(name, ": Not available")
average_rate = 84.5390
year_end_rate = 85.5388

yahoo_values = {
    "Revenue": 19277000000.0,
    "Profit": 3158000000.0,
    "PBT": 4447000000.0,
    "Assets": 17419000000.0,
    "CFO": 4351000000.0
}

converted = {}

for name, value in yahoo_values.items():
    rate = year_end_rate if name == "Assets" else average_rate
    converted[name] = (value * rate) / 10000000

print("Yahoo Finance converted to INR crore")

for name, value in converted.items():
    print(f"{name}: {value:,.2f}")
print("\nINFOSYS YAHOO CASH FLOW - FY2025")
print("--------------------------------")

for field in cashflow.index:
    value = cashflow.loc[field, date]

    if str(value) != "nan":
        print(f"{field}: {value}")
print("\nYAHOO OPERATING CASH FLOW - ALL AVAILABLE YEARS")
print("-----------------------------------------------")

for year in cashflow.columns:
    value = cashflow.loc["Operating Cash Flow", year]
    print(year.date(), ":", value)
import json
import yfinance as yf

stock = yf.Ticker("INFY.NS")

# Load Phddata
file_path = r"C:\Users\PRASANTHI\Downloads\Phddata-main\Phddata-main\data\f\INFY.json"

with open(file_path, "r") as file:
    data = json.load(file)

years = data["years"]
phd_cfo = data["b"]["consolidated"]["k"]["cfo"]

cashflow = stock.cashflow

# Exchange rates calculated earlier
average_rates = {
    2023: 80.2886,
    2024: 82.7868,
    2025: 84.5390,
    2026: 88.3248
}

print("\nINFOSYS CFO COMPARISON")
print("-" * 65)

for year in [2023, 2024, 2025, 2026]:

    index = years.index(year)
    phd_value = phd_cfo[index]

    date = f"{year}-03-31"

    yahoo_value = cashflow.loc["Operating Cash Flow", date]

    converted = (yahoo_value * average_rates[year]) / 10000000

    difference = ((converted - phd_value) / phd_value) * 100

    print(f"\nFY{year}")
    print(f"Phddata CFO: {phd_value:,.2f} crore")
    print(f"Yahoo CFO: {converted:,.2f} crore")
    print(f"Difference: {difference:.2f}%")

import json
import yfinance as yf

symbol = "INFY.NS"
stock = yf.Ticker(symbol)

# Load Phddata
file_path = r"C:\Users\PRASANTHI\Downloads\Phddata-main\Phddata-main\data\f\INFY.json"

with open(file_path, "r") as file:
    data = json.load(file)

years = data["years"]
financials = data["b"]["consolidated"]["k"]

income = stock.financials
balance = stock.balance_sheet
cashflow = stock.cashflow

# Exchange rates
average_rates = {
    2023: 80.2886,
    2024: 82.7868,
    2025: 84.5390,
    2026: 88.3248
}

year_end_rates = {
    2023: 82.1005,
    2024: 83.3930,
    2025: 85.5388,
    2026: 94.3559
}

# Yahoo fields and Phddata fields
field_mapping = {
    "revenue": (income, "Total Revenue"),
    "profit": (income, "Net Income"),
    "pbt": (income, "Pretax Income"),
    "assets": (balance, "Total Assets"),
    "cfo": (cashflow, "Operating Cash Flow")
}

print("\nINFOSYS FIVE-FEATURE VALIDATION")
print("=" * 75)

for year in [2023, 2024, 2025, 2026]:

    date = f"{year}-03-31"
    index = years.index(year)

    print(f"\nFINANCIAL YEAR: {year}")
    print("-" * 75)

    for phd_field, (statement, yahoo_field) in field_mapping.items():

        phd_value = financials[phd_field][index]

        if yahoo_field not in statement.index or date not in statement.columns.astype(str):
            print(f"{phd_field}: Yahoo value unavailable")
            continue

        yahoo_raw = statement.loc[yahoo_field, date]

        if phd_value is None or str(yahoo_raw) == "nan":
            print(f"{phd_field}: Missing value")
            continue

        rate = (
            year_end_rates[year]
            if phd_field == "assets"
            else average_rates[year]
        )

        yahoo_crore = (yahoo_raw * rate) / 10000000

        difference = ((yahoo_crore - phd_value) / phd_value) * 100

        print(f"{phd_field.upper()}:")
        print(f"  Phddata: {phd_value:,.2f} crore")
        print(f"  Yahoo:   {yahoo_crore:,.2f} crore")
        print(f"  Difference: {difference:+.2f}%")
