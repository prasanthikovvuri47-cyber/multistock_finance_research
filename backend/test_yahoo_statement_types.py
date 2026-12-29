
import yfinance as yf

symbol = "INFY.NS"
stock = yf.Ticker(symbol)

print("CONSOLIDATED INCOME STATEMENT")
print(stock.financials.head())

print("\nSTANDALONE INCOME STATEMENT")
print(stock.income_stmt.loc[:, :] if stock.income_stmt is not None else "Unavailable")

print("\nBALANCE SHEET")
print(stock.balance_sheet.head())

print("\nCASH FLOW")
print(stock.cashflow.head())
