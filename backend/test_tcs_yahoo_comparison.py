
import json
import yfinance as yf

# Load TCS Phddata
file_path = r"C:\Users\PRASANTHI\Downloads\Phddata-main\Phddata-main\data\f\TCS.json"

with open(file_path, "r") as file:
    data = json.load(file)

financials = data["b"]["consolidated"]["k"]

phd_features = {}

for feature in ["revenue", "profit", "pbt", "assets", "cfo"]:
    values = dict(zip(data["years"], financials[feature]))
    phd_features[feature] = values

# Fetch Yahoo Finance data
symbol = "TCS.NS"
stock = yf.Ticker(symbol)

info = stock.get_info()
print("Company:", info.get("longName"))
print("Trading Currency:", info.get("currency"))
print("Financial Currency:", info.get("financialCurrency"))

income = stock.income_stmt
balance = stock.balance_sheet
cashflow = stock.cashflow

print("\nYahoo Finance reporting periods:")
print(income.columns)

print("\nYahoo Finance raw values:")

for statement, fields in [
    (income, ["Total Revenue", "Net Income", "Pretax Income"]),
    (balance, ["Total Assets"]),
    (cashflow, ["Operating Cash Flow"])
]:
    for field in fields:
        if field in statement.index:
            print("\n", field)
            print(statement.loc[field])

print("\nPhddata values for comparison:")

for feature in ["revenue", "profit", "pbt", "assets", "cfo"]:
    print("\n", feature.upper())
    for year in [2023, 2024, 2025, 2026]:
        print(year, ":", phd_features[feature].get(year))
