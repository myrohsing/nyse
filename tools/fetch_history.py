import yfinance as yf, os
syms = "AAPL MSFT NVDA AMZN GOOGL META TSLA JPM V JNJ WMT PG XOM HD BAC KO PEP COST DIS NFLX INTC AMD ORCL CSCO MCD NKE PFE T VZ CVX".split()
os.makedirs("data/history", exist_ok=True)
for s in syms:
    df = yf.download(s, period="10y", interval="1d", auto_adjust=True, progress=False)
    if df.empty: print("skip", s); continue
    df.columns = [c[0] if isinstance(c, tuple) else c for c in df.columns]
    df[["Open","High","Low","Close","Volume"]].round(4).to_csv(f"data/history/{s}.csv", index_label="Date")
    print("ok", s, len(df))