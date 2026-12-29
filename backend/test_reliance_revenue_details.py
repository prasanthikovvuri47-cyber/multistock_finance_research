
import json
import yfinance as yf
import pandas as pd

# Load Phddata
file_path = (
    r"C:\Users\PRASANTHI\Downloads"
    r"\Phddata-main\Phddata-main\data\f\RELIANCE.json"
)

with open(file_path, "r") as file:
    data = json.load(file)

years = data["years"]
financials = data["b"]["consolidated"]["k"]

print("COMPANY:", data["name"])

print("\nPHYDATA REVENUE:")

for year, value in zip(years, financials["revenue"]):
    if year in [2023, 2024, 2025, 2026]:
        print(year, ":", value)

# Yahoo Finance
stock = yf.Ticker("RELIANCE.NS")
income = stock.income_stmt

print("\nYAHOO REVENUE-RELATED FIELDS (INR CRORE):")

fields = [
    "Total Revenue",
    "Operating Revenue",
    "Revenue",
    "Operating Income",
    "Gross Profit",
    "Cost Of Revenue",
    "Other Income Expense",
    "Other Non Operating Income Expenses"
]

for field in fields:

    if field not in income.index:
        continue

    print("\nFIELD:", field)

    values = income.loc[field] / 10000000

    print(
        values.loc[
            values.index.year.isin([2023, 2024, 2025, 2026])
        ].round(2)
    )

print("\nFinancial Currency:", stock.get_info().get("financialCurrency"))
