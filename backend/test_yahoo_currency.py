
import yfinance as yf

symbol = "INFY.NS"

stock = yf.Ticker(symbol)

info = stock.get_info()

print("Company:", info.get("longName"))
print("Symbol:", info.get("symbol"))
print("Currency:", info.get("currency"))
print("Financial Currency:", info.get("financialCurrency"))

print("\nStatement reporting periods:")
print(stock.financials.columns)
print(stock.balance_sheet.columns)
print(stock.cashflow.columns)
