
import json
import yfinance as yf
import pandas as pd

# Load original Phddata JSON
file_path = r"C:\Users\PRASANTHI\Downloads\Phddata-main\Phddata-main\data\f\RELIANCE.json"

with open(file_path, "r") as file:
    data = json.load(file)

years = data["years"]
consolidated = data["b"]["consolidated"]

print("COMPANY:", data["name"])
print("\nPhddata consolidated profit values:")

for key in ["profit", "pbt", "revenue"]:
    values = consolidated["k"].get(key, [])

    print(f"\n{key.upper()}")

    for year, value in zip(years, values):
        if year in [2023, 2024, 2025, 2026]:
            print(year, ":", value)

# Yahoo Finance
stock = yf.Ticker("RELIANCE.NS")
income = stock.income_stmt

print("\n\nYAHOO FINANCE INCOME STATEMENT DETAILS")

fields = [
    "Net Income",
    "Net Income Common Stockholders",
    "Net Income Including Noncontrolling Interests",
    "Net Income Continuous Operations",
    "Net Income From Continuing And Discontinued Operation",
    "Net Income From Continuing Operation Net Minority Interest",
    "Pretax Income",
    "Tax Provision",
    "Tax Effect Of Unusual Items",
    "Normalized Income",
    "Diluted NI Availto Com Stockholders"
]

for field in fields:
    if field in income.index:
        print("\n", field)
        print((income.loc[field] / 10000000).round(2))

print("\n\nYahoo statement currency:", stock.get_info().get("financialCurrency"))
