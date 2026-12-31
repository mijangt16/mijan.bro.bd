"""$1,000 per touch of the 200-week SMA, only while the stock was in the S&P 500."""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

HERE = Path(__file__).parent
OUT = HERE / "backtest.json"
MEMBERS = ("https://raw.githubusercontent.com/louissll/sp500-historical-constituents/"
           "main/sp500_historical_components.csv")
today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
if OUT.exists() and json.loads(OUT.read_text())["day"] == today:
    raise SystemExit(0)  # heavy job: once a day is enough

hist = pd.read_csv(MEMBERS, parse_dates=["date"]).sort_values("date")
sets = [{t.strip().replace(".", "-") for t in row.split(",")} for row in hist["tickers"]]
current = set(json.loads((HERE / "data.json").read_text())["symbols"])
tickers = sorted(set().union(current, *sets))

data = yf.download(tickers, start="1992-01-01", interval="1d",
                   auto_adjust=False, progress=False)
close = data["Close"].resample("W-FRI").last()
low = data["Low"].resample("W-FRI").min()
high = data["High"].resample("W-FRI").max()
weeks = close.index

pos = hist["date"].searchsorted(weeks, side="right") - 1
members = [current if d > hist["date"].iloc[-1] else (sets[i] if i >= 0 else set())
           for d, i in zip(weeks, pos)]

value, invested = pd.Series(0.0, index=weeks), pd.Series(0.0, index=weeks)
per, covered = {}, 0
for s in tickers:
    c = close[s].dropna()
    if c.empty:
        continue
    covered += 1
    if len(c) < 200:
        continue
    sma = c.rolling(200).mean().reindex(weeks).shift(1)
    armed, shares, cash, spent, buys = False, 0.0, 0.0, 0, 0
    last = None
    vals, costs = [], []
    for i, (price, lo, hi, line) in enumerate(zip(close[s], low[s], high[s], sma)):
        if price == price:
            last = price
        if s not in members[i]:
            cash += shares * (last or 0)  # sold when removed from the index
            shares, armed = 0.0, False
        elif price == price and line == line:
            if armed and lo <= line:
                shares += 1000 / price
                spent += 1000
                buys += 1
                armed = False
            if hi >= line * 1.10:  # must rise 10% above before the next touch counts
                armed = True
        vals.append(cash + shares * (last or 0))
        costs.append(spent)
    value += vals
    invested += costs
    if buys:
        per[s] = {"buys": buys, "value": round(vals[-1])}

if covered < 0.5 * len(tickers):
    raise SystemExit("Too few stocks downloaded; keeping the old backtest")

keep = invested > 0
OUT.write_text(json.dumps({
    "day": today, "covered": covered, "total": len(tickers), "per": per,
    "dates": [d.strftime("%Y-%m-%d") for d in weeks[keep]],
    "value": [round(v) for v in value[keep]],
    "invested": [round(v) for v in invested[keep]],
}, separators=(",", ":")))
