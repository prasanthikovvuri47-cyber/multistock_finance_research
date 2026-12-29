
import yfinance as yf

symbol = "INFY.NS"

stock = yf.Ticker(symbol)

statements = {
    "INCOME STATEMENT": stock.financials,
    "BALANCE SHEET": stock.balance_sheet,
    "CASH FLOW": stock.cashflow
}

for statement_name, data in statements.items():
    print("\n" + "=" * 60)
    print(statement_name)
    print("=" * 60)

    if data is None or data.empty:
        print("No data available")
        continue

    print("\nAvailable financial fields:")
    for field in data.index:
        print(field)

    print("\nLatest reported values:")
    print(data.iloc[:, 0].to_string())
